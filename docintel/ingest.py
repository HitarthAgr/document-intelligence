"""Turn a PDF or image file into a Document."""
import io
import logging
from typing import Callable, Optional

import pdfplumber
from PIL import Image, ImageOps

from . import config
from .models import Document, Line, Page
from .ocr import ocr_image

logging.getLogger("pdfminer").setLevel(logging.ERROR)  # hides harmless font warnings

MIN_TEXT_CHARS = 40  # fewer than this on a page means it is probably a scan
VIEW_WIDTH = 1100
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


class IngestError(Exception):
    """A problem worth showing to the user in plain words."""


def _view(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    if image.width > VIEW_WIDTH:
        image = image.resize((VIEW_WIDTH, round(image.height * VIEW_WIDTH / image.width)))
    return image


def _native_lines(page) -> list[Line]:
    """Group the PDF's own words into lines, keeping the file's reading order.

    Following the order in which the PDF draws its text (instead of sorting by
    height) stops two-column pages from being mixed together.
    """
    groups: list[list[dict]] = []
    for word in page.extract_words(use_text_flow=True):
        if groups:
            last = groups[-1][-1]
            middle = (word["top"] + word["bottom"]) / 2
            if last["top"] <= middle <= last["bottom"] and word["x0"] >= last["x1"] - 2:
                groups[-1].append(word)
                continue
        groups.append([word])

    # A bullet drawn at a slightly different height ends up alone. Rejoin it.
    joined: list[list[dict]] = []
    for g in groups:
        if joined and len(joined[-1]) == 1 and joined[-1][0]["text"] in "•●▪◦‣–-*":
            joined[-1].extend(g)
        else:
            joined.append(g)

    left, top, right, bottom = page.bbox
    w, h = right - left, bottom - top
    return [
        Line(
            text=" ".join(x["text"] for x in g),
            box=(
                (min(x["x0"] for x in g) - left) / w,
                (min(x["top"] for x in g) - top) / h,
                (max(x["x1"] for x in g) - left) / w,
                (max(x["bottom"] for x in g) - top) / h,
            ),
        )
        for g in joined
    ]


def _tables(page) -> list[list[list[str]]]:
    found = []
    for table in page.extract_tables():
        rows = [[" ".join((cell or "").split()) for cell in row] for row in table]
        rows = [row for row in rows if any(row)]
        if len(rows) >= 2 and len(rows[0]) >= 2:
            found.append(rows)
    return found


def _fit(image: Image.Image) -> Image.Image:
    """Shrink an image whose longest side is over the limit."""
    factor = config.MAX_SIDE / max(image.size)
    if factor >= 1:
        return image
    return image.resize((max(1, round(image.width * factor)), max(1, round(image.height * factor))),
                        Image.Resampling.LANCZOS)


def _render(page, dpi: int) -> Image.Image:
    """Draw a PDF page. Very large pages are drawn at a lower resolution, so the
    oversized image is never created."""
    dpi = min(dpi, config.MAX_SIDE * 72 / max(page.width, page.height))
    return page.to_image(resolution=dpi).original


def _ocr_page(number: int, image: Image.Image) -> Page:
    image = _fit(image)
    lines, tables, straight, skew = ocr_image(image)
    return Page(number, lines, "ocr", _view(straight), tables, skew)


def load(name: str, data: bytes, force_ocr: bool = False,
         progress: Callable[[int, int], None] = lambda done, total: None,
         max_pages: Optional[int] = None) -> Document:
    if not data:
        raise IngestError(f"{name} is empty.")
    if name.lower().endswith(IMAGE_TYPES):
        try:
            image = _fit(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
        except Exception as e:
            raise IngestError(f"{name} could not be opened as an image.") from e
        if image.width < 1500:  # Tesseract wants letters about 30 pixels tall
            factor = min(3, 2000 / image.width, config.MAX_SIDE / max(image.size))
            image = image.resize((round(image.width * factor), round(image.height * factor)),
                                 Image.Resampling.LANCZOS)
        doc = Document(name, [_ocr_page(1, image)])
        progress(1, 1)
        return doc

    try:
        pdf = pdfplumber.open(io.BytesIO(data))
        total = len(pdf.pages)
    except Exception as e:
        raise IngestError(f"{name} could not be opened. It may be damaged or "
                          "locked with a password.") from e
    if max_pages is not None and total > max_pages:
        pdf.close()
        raise IngestError(f"{name} has {total} pages. The limit here is {max_pages} per file.")
    pages = []
    with pdf:
        for i, page in enumerate(pdf.pages, start=1):
            lines = [] if force_ocr else _native_lines(page)
            if sum(len(x.text) for x in lines) >= MIN_TEXT_CHARS:
                view = _view(_render(page, 130))
                pages.append(Page(i, lines, "text layer", view, _tables(page)))
            else:
                pages.append(_ocr_page(i, _render(page, config.OCR_DPI)))
            page.close()  # frees memory on long files
            progress(i, total)
    return Document(name, pages)
