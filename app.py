"""Streamlit interface. Run with: streamlit run app.py"""
import hashlib
import json
import logging
import uuid
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from docintel import config
from docintel.extract import SCHEMAS, custom_schema, extract, guess_type, quick_facts
from docintel.ingest import IMAGE_TYPES, IngestError, load
from docintel.llm import Embedder, ask, chat_model
from docintel.limits import DAILY, LimitReached, hide_keys_in_logs, redact, request, visitor_id
from docintel.models import Line, Page
from docintel.retrieval import Index, chunk_documents

SAMPLES = Path(__file__).parent / "samples"
OWN_FIELDS = "My own fields"
SAMPLE_QUESTIONS = ["Why did sales fall in the third quarter?", "How long are frames covered?",
                    "What is the total due on the invoice?"]
QUESTIONS = {
    "Invoice": ["What is the total due?", "When is payment due?", "What was bought?"],
    "Resume": ["What are this person's main skills?", "Summarise their experience.",
               "What did they study?"],
    "Research paper": ["What problem does this paper solve?", "What are the main results?",
                       "What are the limitations?"],
    None: ["What is this document about?", "What are the key points?",
           "Which dates and amounts are mentioned?"],
}
log = logging.getLogger("docintel")

st.set_page_config(page_title="Document Intelligence", page_icon="📄", layout="wide")
hide_keys_in_logs()
DEMO = config.demo_mode()
state = st.session_state
state.setdefault("docs", {})  # file hash -> Document
state.setdefault("chat", [])  # list of dicts: question, answer or passages
state.setdefault("fields", {})  # (file hash, type) -> (fields, warnings)
state.setdefault("bad_files", {})  # file hash -> message
state.setdefault("types", {})  # file hash -> guessed type or None
state.setdefault("session_id", uuid.uuid4().hex)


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
    log.warning("Gemini request failed: %s: %s", type(error).__name__, text)  # for the owner
    if any(x in text for x in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
        busy = "Gemini is busy or its usage limit was reached. Wait a minute and try again."
        return busy + (" This did not use up a request." if shared_key(key) else "")
    if shared_key(key):  # visitors cannot fix the owner's setup, so skip the details
        return ("The demo could not reach Gemini. This did not use up a request. "
                "Try again later, or add your own API key.")
    if "API key" in text or "API_KEY" in text or "401" in text or "403" in text:
        return "Gemini rejected the API key. Check that it was copied in full."
    if "404" in text or "NOT_FOUND" in text:
        return (f"Gemini could not find the model {config.CHAT_MODEL} or {config.EMBED_MODEL}. "
                "Set a current model name in the .env file.")
    return f"The request to Gemini failed: {text[:300]}"


def shared_key(key: str) -> bool:
    """True when a demo visitor is using the owner's key, so the limits apply."""
    return DEMO and bool(key) and key == config.api_key()


def counted(key: str, visitor: str = ""):
    """Count a request if the limits apply to this key."""
    return request(visitor) if shared_key(key) else nullcontext()


def show_requests_left() -> None:
    """Fill the placeholder in the sidebar. Called again after each request."""
    if shared_key(key):
        limit = config.visitor_limit()
        left = min(DAILY.visitor_left(limit, visitor), DAILY.left(config.daily_limit()))
        with requests_left.container():
            st.markdown(f"**{left} of {limit}** free requests left today")
            st.progress(left / limit if limit else 0.0)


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
    chunks = chunk_documents(list(docs.values()))
    if not key:
        return Index(chunks)
    with counted(key):
        return Index(chunks, Embedder(key))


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

visitor = visitor_id(st.context.headers, st.context.ip_address, state.session_id)
with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader(
        "Add PDFs, scans or photos", accept_multiple_files=True,
        type=["pdf"] + [x.lstrip(".") for x in IMAGE_TYPES])
    if DEMO:
        st.caption(f"Up to {config.DEMO_MAX_FILES} files at a time, "
                   f"{config.DEMO_MAX_PAGES} pages each.")
        if len(uploads or []) > config.DEMO_MAX_FILES:
            st.warning(f"Only the first {config.DEMO_MAX_FILES} files are used.")
            uploads = uploads[:config.DEMO_MAX_FILES]
    use_samples = st.toggle("Use the sample files", value=DEMO,
                            help="A made-up annual report and a tilted scan of an invoice.")
    file_messages = st.container()

    key = config.api_key()
    if DEMO and key:
        requests_left = st.empty()
        with st.expander("Use your own API key", icon=":material/key:"):
            own_key = st.text_input("Gemini API key", type="password",
                                    help="Kept only in this session.").strip()
            st.caption("Removes the request limit. Get a free key at "
                       "[aistudio.google.com](https://aistudio.google.com).")
        key = own_key or key
        if own_key:
            st.caption("Using your own key. No request limit.")
        show_requests_left()
    elif not key:
        key = st.text_input("Gemini API key", type="password",
                            help="Free from aistudio.google.com. Kept only in this session.").strip()
        if not key:
            st.caption("Without a key you can still read, search and view documents. "
                       "Answers and field extraction need one.")

    with st.expander("Advanced options", icon=":material/tune:"):
        force_ocr = st.toggle("Read every page with OCR", value=False,
                              help="Turn this on if a PDF's text comes out garbled.")
        use_images = st.toggle("Let Gemini look at the pages", value=True,
                               help="Sends page images as well as text, so charts can be read.")
        st.caption(f"Model: {config.CHAT_MODEL}")
    st.caption(":material/lock: Text and page images are sent to Google when Gemini is used. "
               "Avoid private documents.")

    state.wanted = []
    with file_messages:
        for upload in uploads or []:
            add_file(upload.name, upload.getvalue(), force_ocr)
        if use_samples:
            for path in sorted(SAMPLES.glob("*.pdf")):
                add_file(path.name, path.read_bytes(), force_ocr)
        for file_key in state.wanted:
            if file_key in state.bad_files:
                st.error(state.bad_files[file_key])

docs = {k: state.docs[k] for k in dict.fromkeys(state.wanted) if k in state.docs}
state.docs = dict(docs)  # forget files that were removed

st.title("Document Intelligence")
st.markdown("Ask questions about PDFs, scans and photos. "
            "Every answer shows the page it came from, so you can check it.")
intro = st.empty()


def show_intro() -> None:
    steps = [
        (":material/upload_file:", "Add a document", "Use the panel on the left, or the samples."),
        (":material/chat:", "Ask a question", "Type your own, or click a suggestion."),
        (":material/fact_check:", "Check the source", "See the exact line highlighted on the page."),
    ]
    with intro.container():
        for number, (column, (icon, title, text)) in enumerate(zip(st.columns(3), steps), 1):
            with column.container(border=True, height="stretch"):
                st.markdown(f"{icon} **{number}. {title}**")
                st.caption(text)


if not docs:
    show_intro()
    st.info("Add a file on the left to begin. Nothing to hand? Turn on **Use the sample files**.",
            icon=":material/arrow_back:")
    st.stop()

for k, d in docs.items():
    if k not in state.types:
        state.types[k] = guess_type(d)
only_samples = use_samples and not uploads
st.markdown(" ".join(
    f":gray-badge[:material/description: {d.name.replace('[', '(').replace(']', ')')} · "
    f"{len(d.pages)} page{'s' if len(d.pages) > 1 else ''}]" for d in docs.values()))

index = get_index(docs, key, only_samples)
show_requests_left()
if state.index_warning:
    st.warning(state.index_warning)
pages = {(d.name, p.number): p for d in docs.values() for p in d.pages}
ask_tab, extract_tab, pages_tab = st.tabs([
    ":material/chat: Ask a question", ":material/table_view: Pull out details",
    ":material/visibility: View pages"])


# ---------- Ask ----------
def show_turn(turn: dict, newest: bool) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar=":material/description:"):
        if "passages" in turn:
            st.write("These passages match best:" if turn["passages"]
                     else "No passage contains those words.")
            for chunk in turn["passages"]:
                with st.expander(f"{chunk.doc}, page {chunk.page}"):
                    st.text(chunk.text)
            return
        answer = turn["answer"]
        st.markdown(answer.text)
        for number, citation in enumerate(answer.citations):
            quote = citation.quote if len(citation.quote) <= 90 else citation.quote[:90] + "…"
            page = pages.get((citation.chunk.doc, citation.chunk.page))
            with st.expander(f"{'✅' if citation.verified else '⚠️'} {citation.chunk.doc}, "
                             f"page {citation.chunk.page}: “{quote}”",
                             expanded=newest and number == 0):
                if not citation.verified:
                    st.caption("This quote is not in the page's text. It may have been read from "
                               "the page image, so check it yourself.")
                if page:
                    st.image(highlight(page, citation.lines), width=700)


with ask_tab:
    # A clicked suggestion is stored by its button and handled here like a typed question.
    question = st.chat_input("Ask about your documents") or state.pop("suggested", None)
    if question:
        turn = {"question": question}
        if key:
            with st.spinner("Reading the relevant pages"):
                try:
                    history = [(t["question"], t["answer"].text)
                               for t in state.chat if "answer" in t]
                    with counted(key, visitor):
                        turn["answer"] = ask(question, index, list(docs.values()),
                                             chat_model(key), history, use_images)
                except LimitReached as e:
                    st.warning(str(e))
                except Exception as e:
                    st.error(friendly(e, key))
            show_requests_left()
        else:
            turn["passages"] = index.search(question, k=3)
        if len(turn) > 1:
            state.chat.append(turn)
    if not state.chat:
        show_intro()
        st.caption("Not sure what to ask? Try one of these:")
        ideas = SAMPLE_QUESTIONS if only_samples else QUESTIONS[state.types[next(iter(docs))]]
        for column, idea in zip(st.columns(len(ideas)), ideas):
            column.button(idea, width="stretch",
                          on_click=lambda text=idea: state.update(suggested=text))
    for position, turn in enumerate(reversed(state.chat)):  # newest first, next to the input
        show_turn(turn, newest=position == 0)

# ---------- Extract ----------
with extract_tab:
    st.caption("Turn a document into a neat table that you can download.")
    left, right = st.columns(2)
    doc_key = left.selectbox("Document", list(docs), format_func=lambda k: docs[k].name)
    guess = state.types[doc_key]
    kinds = [*SCHEMAS, OWN_FIELDS]
    kind = right.selectbox("Type", kinds, index=kinds.index(guess) if guess else None,
                           placeholder="Choose a type", key=f"type_{doc_key}")
    if guess and kind == guess:
        st.caption(f":material/auto_awesome: This looks like a document of type "
                   f"**{guess.lower()}**. Change it above if that is wrong.")
    elif guess and kind in SCHEMAS:
        st.warning(f"This looks more like type **{guess.lower()}** than **{kind.lower()}**, "
                   "so many fields may come back empty.")
    elif not guess and kind is None:
        st.caption(f"The type is not clear from the text. Choose one, or pick **{OWN_FIELDS}** "
                   "to name what you need.")
    wanted_fields = ""
    if kind == OWN_FIELDS:
        wanted_fields = st.text_input("Fields to find, separated by commas",
                                      placeholder="policy number, expiry date, insured amount")
    slot = (doc_key, kind, wanted_fields)
    if st.button("Extract fields", type="primary", disabled=not key or not kind,
                 help=None if key else "Add a Gemini API key on the left first."):
        with st.spinner("Extracting"):
            try:
                schema = SCHEMAS.get(kind) or custom_schema(wanted_fields)
                with counted(key, visitor):
                    state.fields[slot] = extract(docs[doc_key], schema, chat_model(key))
            except LimitReached as e:
                st.warning(str(e))
            except ValueError as e:
                st.error(redact(str(e), key))
            except Exception as e:
                st.error(friendly(e, key))
        show_requests_left()

    if slot in state.fields:
        fields, warnings = state.fields[slot]
        for warning in warnings:
            st.warning(warning)
        labels = {k: k.replace("_", " ").capitalize() for k in fields}
        simple = {labels[k]: display(v) for k, v in fields.items()
                  if v is not None and not isinstance(v, list)}
        if simple:
            st.table(pd.DataFrame(simple.items(), columns=["Field", "Value"]).set_index("Field"))
        for name, value in fields.items():
            if isinstance(value, list) and value:
                st.subheader(labels[name])
                if isinstance(value[0], dict):
                    table = pd.DataFrame(value).dropna(axis="columns", how="all")
                    table.columns = [c.replace("_", " ").capitalize() for c in table.columns]
                    st.dataframe(table, hide_index=True)
                else:
                    st.markdown("\n".join(f"- {x}" for x in value))
        missing = [labels[k] for k, v in fields.items() if v is None or v == []]
        if missing:
            st.caption(f"Not found in the document: {', '.join(missing)}.")
        st.download_button("Download as JSON", json.dumps(fields, indent=2, ensure_ascii=False),
                           f"{Path(docs[doc_key].name).stem}_fields.json", "application/json",
                           icon=":material/download:")

    facts = {k: v for k, v in quick_facts(docs[doc_key]).items() if v}
    if facts:
        with st.expander("Emails, dates and amounts spotted in the text (no AI used)"):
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
