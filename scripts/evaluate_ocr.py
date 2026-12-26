"""Measure OCR errors on damaged pages whose true text is known.

CER = character error rate, WER = word error rate. Lower is better.
Usage: python scripts/evaluate_ocr.py
"""
import re
import sys
import tempfile
from pathlib import Path

import jiwer
import numpy as np
import pdfplumber
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Spacer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from make_samples import make_pdf, render, scan_effect  # noqa: E402

from docintel import config  # noqa: E402
from docintel.ocr import ocr_image, read_plain  # noqa: E402

TEXTS = [
    "The museum opens at nine in the morning and closes at half past five. Visitors with a "
    "yearly pass may enter from 8:30 through the east gate. Tickets cost 120 rupees for adults "
    "and 40 rupees for children under twelve. Guided walks begin every hour and last 45 minutes.",
    "Store the samples between 2 and 8 degrees. Record the batch number, the date and the name "
    "of the technician on form QA-17. If the seal is broken, reject the container and inform the "
    "supervisor within 24 hours. Rejected containers are kept for 90 days and then destroyed.",
    "The tenant shall pay a monthly rent of INR 18,500 on or before the fifth day of each month. "
    "A deposit equal to two months of rent is held by the owner and returned within 21 days of "
    "the end of the agreement, less the cost of any repairs beyond ordinary wear.",
]
CONDITIONS = {
    "Clean page": dict(angle=0, shadow=0, noise=0),
    "Tilted 2 degrees": dict(angle=2, shadow=0, noise=4),
    "Tilted 6 degrees": dict(angle=6, shadow=0, noise=4),
    "Dark shadow": dict(angle=0, shadow=0.75, noise=8),
    "Heavy grain": dict(angle=0, shadow=0.2, noise=45),
    "Tilt, shadow and grain": dict(angle=-5, shadow=0.7, noise=30),
}


def tidy(text):
    return re.sub(r"\s+", " ", text).strip()


def main():
    config.setup_tesseract()
    styles = getSampleStyleSheet()
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, text in enumerate(TEXTS):
            path = Path(tmp) / f"{i}.pdf"
            story = []
            for size in (9, 11, 13):
                style = styles["BodyText"].clone(f"s{size}", fontSize=size, leading=size * 1.4)
                story += [Paragraph(text, style), Spacer(1, 14)]
            make_pdf(path, story)
            with pdfplumber.open(path) as pdf:
                truth = tidy(pdf.pages[0].extract_text())
            pages.append((truth, render(path)[0]))

    print("| Condition | CER, plain Tesseract | CER, this pipeline | "
          "WER, plain Tesseract | WER, this pipeline |")
    print("|---|---|---|---|---|")
    for name, damage in CONDITIONS.items():
        truths, plain, ours = [], [], []
        for i, (truth, image) in enumerate(pages):
            damaged = scan_effect(image, seed=i, **damage)
            gray = np.array(damaged.convert("L"))
            truths.append(truth)
            plain.append(tidy(" ".join(x.text for x in read_plain(gray))))
            ours.append(tidy(" ".join(x.text for x in ocr_image(damaged)[0])))
        row = [jiwer.cer(truths, plain), jiwer.cer(truths, ours),
               jiwer.wer(truths, plain), jiwer.wer(truths, ours)]
        print(f"| {name} | " + " | ".join(f"{x:.1%}" for x in row) + " |")


if __name__ == "__main__":
    main()
