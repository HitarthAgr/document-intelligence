"""Create the sample files. All companies, people and numbers are made up.

Usage: python scripts/make_samples.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2
from PIL import Image
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "samples"
S = getSampleStyleSheet()
GRID = TableStyle([
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8ecef")),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
])


def make_pdf(path, story):
    SimpleDocTemplate(str(path), pagesize=A4, title=path.stem).build(story)


def paragraphs(*texts):
    return [x for t in texts for x in (Paragraph(t, S["BodyText"]), Spacer(1, 6))]


def report():
    chart = Drawing(420, 190)
    bars = VerticalBarChart()
    bars.x, bars.y, bars.width, bars.height = 40, 25, 360, 150
    bars.data = [(412, 468, 391, 530)]
    bars.categoryAxis.categoryNames = ["Q1", "Q2", "Q3", "Q4"]
    bars.valueAxis.valueMin = 0
    bars.bars[0].fillColor = colors.HexColor("#1f6f78")
    chart.add(bars)
    return [
        Paragraph("Neelgiri Cycles: Annual Operations Report 2025", S["Title"]),
        Paragraph("Summary", S["Heading2"]),
        *paragraphs(
            "Neelgiri Cycles is a fictional bicycle maker used to demonstrate this project. "
            "The company sold 1,801 bicycles in 2025, up from 1,540 in 2024. Growth came mainly "
            "from the city range, while the mountain range stayed flat.",
            "Sales fell in the third quarter because the Hosur assembly line was closed for "
            "nineteen days after a flood. Production returned to normal on 4 September 2025."),
        Paragraph("Bicycles sold per quarter", S["Heading2"]), chart,
        PageBreak(),
        Paragraph("Sales by range", S["Heading2"]),
        Table([["Range", "Units", "Average price (INR)", "Return rate"],
               ["City", "1,120", "18,400", "2.1%"],
               ["Mountain", "430", "32,750", "3.8%"],
               ["Kids", "251", "9,200", "1.4%"]], style=GRID),
        Spacer(1, 12),
        Paragraph("Warranty", S["Heading2"]),
        *paragraphs(
            "Frames are covered for five years and moving parts for one year. Claims must be "
            "raised within 30 days of finding the fault, with the original receipt.",
            "The most common claim was a loose bottom bracket, which made up 41 of 96 claims. "
            "A new supplier, Tarang Bearings, was appointed in November to address this."),
        Paragraph("Plans for 2026", S["Heading2"]),
        *paragraphs(
            "The board approved a budget of INR 2.4 crore for an electric city model. The first "
            "prototype is due in June 2026, and Meera Kulkarni will lead the project."),
    ]


def invoice():
    return [
        Paragraph("TAX INVOICE", S["Title"]),
        *paragraphs(
            "Tarang Bearings Pvt Ltd<br/>14 Foundry Road, Coimbatore",
            "Invoice number: TB-2025-0917<br/>Invoice date: 18/11/2025<br/>Due date: 18/12/2025",
            "Bill to: Neelgiri Cycles, Hosur"),
        Spacer(1, 10),
        Table([["Description", "Qty", "Unit price", "Amount"],
               ["Bottom bracket set BB-68", "200", "640.00", "128,000.00"],
               ["Headset bearing 44 mm", "150", "310.00", "46,500.00"],
               ["Assembly grease 1 kg", "12", "425.00", "5,100.00"]],
              colWidths=[210, 60, 90, 90], style=GRID),
        Spacer(1, 12),
        *paragraphs("Subtotal: INR 179,600.00", "GST at 18%: INR 32,328.00",
                    "Total due: INR 211,928.00",
                    "Payment is due within 30 days. Late payments are charged 1.5% per month."),
    ]


def scan_effect(image: Image.Image, angle=2.5, shadow=0.45, noise=10, seed=0) -> Image.Image:
    """Make a clean page look like a phone photo: tilted, shadowed, grainy."""
    rng = np.random.default_rng(seed)
    img = np.array(image.convert("L"))
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    img = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    ramp = 1 - shadow * np.linspace(0, 1, w, dtype=np.float32)[None, :] ** 1.5
    img = img * ramp + rng.normal(0, noise, img.shape).astype(np.float32)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def render(path, dpi=200) -> list[Image.Image]:
    with pypdfium2.PdfDocument(str(path)) as pdf:
        return [pdf[i].render(scale=dpi / 72).to_pil() for i in range(len(pdf))]


def main():
    OUT.mkdir(exist_ok=True)
    make_pdf(OUT / "annual_report.pdf", report())
    clean = OUT / "_clean_invoice.pdf"
    make_pdf(clean, invoice())
    scan_effect(render(clean)[0]).convert("RGB").save(
        OUT / "scanned_invoice.pdf", resolution=200, quality=80)
    clean.unlink()
    print("Samples written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
