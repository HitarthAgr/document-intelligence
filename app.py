"""Streamlit interface. Run with: streamlit run app.py"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from docintel import config
from docintel.extract import SCHEMAS, custom_schema, extract, quick_facts
from docintel.ingest import IMAGE_TYPES, IngestError, load
from docintel.llm import Embedder, ask, chat_model
from docintel.limits import (DAILY, LimitReached, hide_keys_in_logs, redact, session_left,
                             spend_daily, spend_request)
from docintel.models import Line, Page
from docintel.retrieval import Index, chunk_documents

SAMPLES = Path(__file__).parent / "samples"

st.set_page_config(page_title="Document Intelligence", page_icon="📄", layout="wide")
hide_keys_in_logs()
DEMO = config.demo_mode()
state = st.session_state
state.setdefault("docs", {})  # file hash -> Document
state.setdefault("chat", [])  # list of dicts: question, answer or passages
state.setdefault("fields", {})  # (file hash, type) -> (fields, warnings)
state.setdefault("bad_files", {})  # file hash -> message


def highlight(page: Page, lines: list[Line]) -> Image.Image:
    image = page.image.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for line in lines:
        x0, y0, x1, y1 = line.box
        draw.rectangle((x0 * image.width - 4, y0 * image.height - 3,
                        x1 * image.width + 4, y1 * image.height + 3), fill=(255, 196, 0, 95))
    return Image.alpha_composite(image, layer).convert("RGB")


def table_frame(rows: list[list[str]]) -> pd.DataFrame:
    """Use the first row as headings when it can serve as headings."""
    head = rows[0]
    if all(head) and len(set(head)) == len(head) and all(len(r) == len(head) for r in rows):
        return pd.DataFrame(rows[1:], columns=head)
    return pd.DataFrame(rows)


def display(value) -> str:
    if value is None:
        return "Not found"
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def friendly(error: Exception, key: str) -> str:
    text = redact(str(error), key)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "Gemini's usage limit was reached. Wait a minute and try again."
    if shared_key(key):  # visitors cannot fix the owner's setup, so skip the details
        return "The demo could not reach Gemini. Try again later, or add your own API key."
    if "API key" in text or "API_KEY" in text or "401" in text or "403" in text:
        return "Gemini rejected the API key. Check that it was copied in full."
    if "404" in text or "NOT_FOUND" in text:
        return (f"Gemini could not find the model {config.CHAT_MODEL} or {config.EMBED_MODEL}. "
                "Set a current model name in the .env file.")
    return f"The request to Gemini failed: {text[:300]}"


def shared_key(key: str) -> bool:
    """True when a demo visitor is using the owner's key, so the limits apply."""
    return DEMO and bool(key) and key == config.api_key()


def show_requests_left() -> None:
    """Fill the placeholder in the sidebar. Called again after each request."""
    if shared_key(key):
        today = DAILY.left(config.daily_limit())
        requests_left.info(f"Requests left: {min(session_left(state), today)} for you, "
                           f"{today} today for all visitors.")


def add_file(name: str, data: bytes, force_ocr: bool) -> None:
    key = hashlib.sha256(data + bytes([force_ocr])).hexdigest()
    state.wanted.append(key)
    if key in state.docs or key in state.bad_files:
        return
    bar = st.progress(0.0, text=f"Reading {name}")
    try:
        state.docs[key] = load(name, data, force_ocr, lambda done, total: bar.progress(
            done / total, text=f"Reading {name}: page {done} of {total}"),
            max_pages=config.DEMO_MAX_PAGES if DEMO else None)
    except IngestError as e:
        state.bad_files[key] = str(e)
    bar.empty()


def build_index(docs: dict, key: str) -> Index:
    if shared_key(key):
        spend_daily()
    return Index(chunk_documents(list(docs.values())), Embedder(key) if key else None)


@st.cache_resource(show_spinner=False, max_entries=2)
def shared_sample_index(signature: tuple, _docs: dict, _key: str) -> Index:
    """One index of the sample files for all demo visitors. Without this, each
    visit would use up one of the day's requests before a question is asked."""
    return build_index(_docs, _key)


def get_index(docs: dict, key: str, only_samples: bool) -> Index:
    """Rebuild the search index only when the files or the API key change."""
    signature = (tuple(docs), hashlib.sha256(key.encode()).hexdigest())
    if state.get("index_for") != signature:
        state.index_warning = ""
        with st.spinner("Preparing search"):
            try:
                if only_samples and shared_key(key):
                    state.index = shared_sample_index(signature, docs, key)
                else:
                    state.index = build_index(docs, key)
            except Exception as e:
                state.index = build_index(docs, "")
                reason = str(e) if isinstance(e, LimitReached) else friendly(e, key)
                state.index_warning = f"{reason} Searching by keywords only for now."
        state.index_for = signature
    return state.index


# ---------- Sidebar ----------
if not config.setup_tesseract():
    st.error("Tesseract is not installed, so scanned pages cannot be read. "
             "See the setup steps in the README, then restart the app.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "PDFs, scans or photos", accept_multiple_files=True,
        type=["pdf"] + [x.lstrip(".") for x in IMAGE_TYPES])
    if DEMO:
        st.caption(f"Demo limits: {config.DEMO_MAX_FILES} files at a time, "
                   f"{config.DEMO_MAX_PAGES} pages per file.")
        if len(uploads or []) > config.DEMO_MAX_FILES:
            st.warning(f"Only the first {config.DEMO_MAX_FILES} files are used.")
            uploads = uploads[:config.DEMO_MAX_FILES]
    use_samples = st.toggle("Use the sample files", value=DEMO)
    force_ocr = st.toggle("Read every page with OCR", value=False,
                          help="Turn this on if a PDF's text comes out garbled.")
    state.wanted = []
    for upload in uploads or []:
        add_file(upload.name, upload.getvalue(), force_ocr)
    if use_samples:
        for path in sorted(SAMPLES.glob("*.pdf")):
            add_file(path.name, path.read_bytes(), force_ocr)
    for file_key in state.wanted:
        if file_key in state.bad_files:
            st.error(state.bad_files[file_key])

    st.header("Gemini")
    key = config.api_key()
    if DEMO:
        requests_left = st.empty()
        own_key = st.text_input("Your own API key (optional)", type="password",
                                help="Removes the request limits. Free from aistudio.google.com. "
                                     "Kept only in this session.").strip()
        key = own_key or key
        if own_key:
            st.caption(f"Using your own key with {config.CHAT_MODEL}. No request limits.")
        show_requests_left()
    elif key:
        st.caption(f"Using the key from your .env file with {config.CHAT_MODEL}.")
    else:
        key = st.text_input("API key", type="password",
                            help="Free from aistudio.google.com. Kept only in this session.").strip()
        if not key:
            st.caption("Without a key you can still read, search and view documents. "
                       "Answers and field extraction need one.")
    use_images = st.toggle("Let Gemini look at the pages", value=True,
                           help="Sends page images as well as text, so charts can be read.")
    st.caption("With a key, text and page images are sent to Google. "
               "Avoid private documents on the free tier.")

docs = {k: state.docs[k] for k in dict.fromkeys(state.wanted) if k in state.docs}
state.docs = dict(docs)  # forget files that were removed

st.title("Document Intelligence")
if not docs:
    st.write("Add a PDF, scan or photo on the left to ask questions about it and pull out its "
             "details. To try it first, turn on **Use the sample files**.")
    st.stop()

index = get_index(docs, key, only_samples=use_samples and not uploads)
show_requests_left()
if state.index_warning:
    st.warning(state.index_warning)
pages = {(d.name, p.number): p for d in docs.values() for p in d.pages}
ask_tab, extract_tab, pages_tab = st.tabs(["Ask", "Extract fields", "Pages"])


# ---------- Ask ----------
def show_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if "passages" in turn:
            st.write("These passages match best:" if turn["passages"]
                     else "No passage contains those words.")
            for chunk in turn["passages"]:
                with st.expander(f"{chunk.doc}, page {chunk.page}"):
                    st.text(chunk.text)
            return
        answer = turn["answer"]
        st.markdown(answer.text)
        for citation in answer.citations:
            page = pages.get((citation.chunk.doc, citation.chunk.page))
            with st.expander(f"{'✅' if citation.verified else '⚠️'} {citation.chunk.doc}, "
                             f"page {citation.chunk.page}: “{citation.quote[:90]}”"):
                if not citation.verified:
                    st.caption("This quote is not in the page's text. It may have been read from "
                               "the page image, so check it yourself.")
                if page:
                    st.image(highlight(page, citation.lines), width=700)


with ask_tab:
    question = st.chat_input("Ask about your documents")
    if question:
        turn = {"question": question}
        if key:
            with st.spinner("Reading the relevant pages"):
                try:
                    if shared_key(key):
                        spend_request(state)
                        show_requests_left()
                    history = [(t["question"], t["answer"].text)
                               for t in state.chat if "answer" in t]
                    turn["answer"] = ask(question, index, list(docs.values()), chat_model(key),
                                         history, use_images)
                except LimitReached as e:
                    st.warning(str(e))
                except Exception as e:
                    st.error(friendly(e, key))
        else:
            turn["passages"] = index.search(question, k=3)
        if len(turn) > 1:
            state.chat.append(turn)
    for turn in reversed(state.chat):  # newest first, next to the question box
        show_turn(turn)

# ---------- Extract ----------
with extract_tab:
    left, right = st.columns(2)
    doc_key = left.selectbox("Document", list(docs), format_func=lambda k: docs[k].name)
    kind = right.selectbox("Type", [*SCHEMAS, "My own fields"])
    wanted_fields = ""
    if kind == "My own fields":
        wanted_fields = st.text_input("Fields to find, separated by commas",
                                      placeholder="policy number, expiry date, insured amount")
    slot = (doc_key, kind, wanted_fields)
    if st.button("Extract fields", type="primary", disabled=not key,
                 help=None if key else "Add a Gemini API key on the left first."):
        with st.spinner("Extracting"):
            try:
                schema = SCHEMAS.get(kind) or custom_schema(wanted_fields)
                if shared_key(key):
                    spend_request(state)
                    show_requests_left()
                state.fields[slot] = extract(docs[doc_key], schema, chat_model(key))
            except LimitReached as e:
                st.warning(str(e))
            except ValueError as e:
                st.error(redact(str(e), key))
            except Exception as e:
                st.error(friendly(e, key))

    if slot in state.fields:
        fields, warnings = state.fields[slot]
        for warning in warnings:
            st.warning(warning)
        simple = {k.replace("_", " ").capitalize(): display(v)
                  for k, v in fields.items() if not isinstance(v, list)}
        if simple:
            st.table(pd.DataFrame(simple.items(), columns=["Field", "Value"]).set_index("Field"))
        for name, value in fields.items():
            if isinstance(value, list) and value:
                st.subheader(name.replace("_", " ").capitalize())
                if isinstance(value[0], dict):
                    st.dataframe(pd.DataFrame(value), hide_index=True)
                else:
                    st.markdown("\n".join(f"- {x}" for x in value))
        st.download_button("Download JSON", json.dumps(fields, indent=2, ensure_ascii=False),
                           f"{Path(docs[doc_key].name).stem}_fields.json", "application/json")

    facts = {k: v for k, v in quick_facts(docs[doc_key]).items() if v}
    if facts:
        st.subheader("Found by pattern matching")
        st.table(pd.DataFrame([(k, ", ".join(v)) for k, v in facts.items()],
                              columns=["Field", "Value"]).set_index("Field"))

# ---------- Pages ----------
with pages_tab:
    label = st.selectbox("Page", list(pages), format_func=lambda x: f"{x[0]}, page {x[1]}")
    page = pages[label]
    if page.method == "ocr":
        note = f"Read with OCR. Average confidence {page.confidence:.0f}%."
        if page.skew:
            note += f" Straightened by {abs(page.skew):.1f} degrees."
    else:
        note = "Read from the PDF's own text."
    st.caption(note)
    left, right = st.columns(2)
    left.image(page.image)
    with right:
        for rows in page.tables:
            st.dataframe(table_frame(rows), hide_index=True)
        st.text(page.text or "No text was found on this page.")
