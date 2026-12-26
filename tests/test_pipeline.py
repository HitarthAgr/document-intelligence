import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docintel.extract import (Invoice, LineItem, check_invoice, custom_schema, extract, guess_type,
                              quick_facts)
from docintel.ingest import IngestError, load
from docintel.llm import ChatWithBackup, Evidence, Reply, ask, check_quote
from docintel.models import Document, Line, Page
from docintel.preprocess import estimate_skew, rotate
from docintel.retrieval import Index, chunk_documents

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


class FakeLLM:
    """Stands in for Gemini, so the tests need no key and no internet."""

    def __init__(self, reply):
        self.reply, self.messages = reply, None

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.messages = messages
        return self.reply(messages) if callable(self.reply) else self.reply


@pytest.fixture(scope="module")
def report():
    return load("annual_report.pdf", (SAMPLES / "annual_report.pdf").read_bytes())


@pytest.fixture(scope="module")
def scan():
    return load("scanned_invoice.pdf", (SAMPLES / "scanned_invoice.pdf").read_bytes())


def test_digital_pdf_uses_text_layer_and_finds_table(report):
    assert [p.method for p in report.pages] == ["text layer"] * 2
    assert report.pages[1].tables[0][1] == ["City", "1,120", "18,400", "2.1%"]


def test_scan_is_straightened_and_read(scan):
    page = scan.pages[0]
    assert page.method == "ocr"
    assert abs(page.skew + 2.5) < 0.3
    assert "TB-2025-0917" in page.text and "211,928.00" in page.text


def test_table_is_read_from_a_scan(scan):
    table = scan.pages[0].tables[0]
    assert table[0] == ["Description", "Qty", "Unit price", "Amount"]
    assert table[2] == ["Headset bearing 44 mm", "150", "310.00", "46,500.00"]


def test_skew_estimate():
    page = np.full((1000, 800), 255, np.uint8)
    page[100:900:40, 100:700] = 0
    page[101:900:40, 100:700] = 0
    assert estimate_skew(page) == 0.0
    assert abs(estimate_skew(rotate(page, 4)) + 4) < 0.3


def test_blank_page_and_bad_files():
    buffer = io.BytesIO()
    Image.new("RGB", (900, 1200), "white").save(buffer, "PNG")
    assert load("blank.png", buffer.getvalue()).pages[0].text == ""
    for name, data in [("a.pdf", b""), ("a.pdf", b"not a pdf"), ("a.png", b"not an image")]:
        with pytest.raises(IngestError):
            load(name, data)


def test_chunks_stay_on_one_page_and_lose_nothing(report):
    chunks = chunk_documents([report])
    for page in report.pages:
        joined = "\n".join(c.text for c in chunks if c.page == page.number)
        assert all(line.text in joined for line in page.lines)


@pytest.mark.parametrize("question, page, expected", [
    ("How long are frames covered?", 2, "five years"),
    ("Why did sales fall in the third quarter?", 1, "flood"),
    ("Who will lead the electric model project?", 2, "Meera Kulkarni"),
])
def test_keyword_search(report, scan, question, page, expected):
    best = Index(chunk_documents([report, scan])).search(question)[0]
    assert (best.doc, best.page) == ("annual_report.pdf", page)
    assert expected in best.text


def test_embeddings_find_what_keywords_miss(report):
    class FakeEmbedder:
        def embed_documents(self, texts):
            return [[1, 0] if "Warranty" in t else [0, 1] for t in texts]

        def embed_query(self, text):
            return [1, 0]

    chunks = chunk_documents([report])
    assert Index(chunks).search("guarantee") == []
    assert "Warranty" in Index(chunks, FakeEmbedder()).search("guarantee")[0].text


def test_answer_citations_are_checked(report):
    index = Index(chunk_documents([report]))
    source = index.search("How long are frames covered?")[0].id
    llm = FakeLLM(Reply(found=True, answer="Five years.", evidence=[
        Evidence(source=source, quote="Frames are covered for five years"),
        Evidence(source=source, quote="Frames are covered for ten years"),
        Evidence(source=999, quote="Invented source"),
    ]))
    answer = ask("How long are frames covered?", index, [report], llm)
    assert [c.verified for c in answer.citations] == [True, False]
    assert "Frames are covered" in answer.citations[0].lines[0].text
    kinds = [block["type"] for block in llm.messages[1].content]
    assert "image_url" in kinds


def test_quote_across_two_lines_highlights_both(report):
    chunk = Index(chunk_documents([report])).search("nineteen days flood")[0]
    ok, lines = check_quote("closed for nineteen days after a flood", chunk)
    assert ok and len(lines) == 2


def test_invoice_arithmetic_check():
    good = Invoice(line_items=[LineItem(description="Pen", quantity=2, unit_price=5, amount=10)],
                   subtotal=10, tax=1.8, total=11.8)
    assert check_invoice(good) == []
    assert len(check_invoice(good.model_copy(update={"total": 17.8}))) == 1
    assert check_invoice(Invoice()) == []


def test_custom_fields(scan):
    schema = custom_schema("Invoice number, Class, , Late fee (%)")
    fields, _ = extract(scan, schema, FakeLLM(schema(field_invoice_number="TB-2025-0917")))
    assert fields == {"invoice_number": "TB-2025-0917", "class": None, "late_fee": None}
    with pytest.raises(ValueError):
        custom_schema(" , ")


def test_quick_facts(scan):
    assert quick_facts(scan)["Dates"] == ["18/11/2025", "18/12/2025"]


RESUME = """Asha Rao
asha@example.com | github.com/asharao
Education
B.Tech in Computer Science, CGPA 8.7
Experience
Intern, Example Corp: automated invoice processing and GST reports
Projects
Invoice reader with OCR
Skills: Python, SQL"""
PAPER = """Reading Tables from Scans
Abstract
In this paper we propose a new method [1].
1. Introduction
Smith et al. showed that scans are hard [2, 3].
References"""


@pytest.mark.parametrize("text, expected", [
    (RESUME, "Resume"), (PAPER, "Research paper"),
    ("Dear Sir, thank you for the invoice.", None), ("", None),
])
def test_guess_type(text, expected):
    lines = [Line(x, (0, 0, 1, 1)) for x in text.split("\n")]
    assert guess_type(Document("x", [Page(1, lines, "ocr", None)])) == expected


def test_guess_type_of_samples(report, scan):
    assert guess_type(scan) == "Invoice"
    assert guess_type(report) is None


def test_backup_model_is_used_when_the_first_fails():
    from langchain_core.runnables import RunnableLambda

    class Model:
        def __init__(self, run):
            self.run = run

        def with_structured_output(self, schema):
            return RunnableLambda(self.run)

    def busy(messages):
        raise RuntimeError("503 UNAVAILABLE")

    def answer(messages):
        return "answer"

    assert ChatWithBackup([Model(busy), Model(answer)]).with_structured_output(None).invoke("x") == "answer"
    with pytest.raises(RuntimeError, match="503"):
        ChatWithBackup([Model(busy), Model(busy)]).with_structured_output(None).invoke("x")
