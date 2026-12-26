"""Tesseract OCR that keeps the position and confidence of every line."""
import cv2
import numpy as np
import pytesseract
from PIL import Image

from . import config
from .models import Line
from .preprocess import (denoise, estimate_skew, flatten_background, grid_masks, noise_level,
                         rotate, table_cells)

NOISY = 6.0


def _words(gray: np.ndarray) -> list[dict]:
    data = pytesseract.image_to_data(
        gray, lang=config.OCR_LANG, config="--oem 1 --psm 3",
        output_type=pytesseract.Output.DICT,
    )
    return [
        dict(text=text.strip(), conf=float(data["conf"][i]),
             x0=data["left"][i], y0=data["top"][i],
             x1=data["left"][i] + data["width"][i], y1=data["top"][i] + data["height"][i],
             line=(data["block_num"][i], data["par_num"][i], data["line_num"][i]))
        for i, text in enumerate(data["text"])
        if text.strip() and float(data["conf"][i]) >= 0
    ]


def _to_line(words: list[dict], shape) -> Line:
    h, w = shape[:2]
    return Line(
        text=" ".join(x["text"] for x in words),
        box=(min(x["x0"] for x in words) / w, min(x["y0"] for x in words) / h,
             max(x["x1"] for x in words) / w, max(x["y1"] for x in words) / h),
        confidence=sum(x["conf"] for x in words) / len(words),
    )


def _lines(words: list[dict], shape) -> list[Line]:
    groups: dict[tuple, list[dict]] = {}
    for word in words:
        groups.setdefault(word["line"], []).append(word)
    return [_to_line(g, shape) for g in groups.values()]


def read_plain(gray: np.ndarray) -> list[Line]:
    """Tesseract with no clean-up. Used as the baseline in the evaluation."""
    return _lines(_words(gray), gray.shape)


def _read_tables(words: list[dict], tables: list[list[tuple]], shape):
    """Put words into table cells. Returns (tables, table lines, words left over)."""
    used, grids, lines = set(), [], []
    for cells in tables:
        rows: list[list[tuple]] = []
        for cell in sorted(cells, key=lambda c: c[1]):
            if rows and abs(cell[1] - rows[-1][0][1]) < rows[-1][0][3] / 2:
                rows[-1].append(cell)
            else:
                rows.append([cell])
        grid, grid_lines, taken = [], [], set()
        for row in rows:
            texts, row_words = [], []
            for x, y, w, h in sorted(row):
                inside = [
                    i for i, t in enumerate(words)
                    if x <= (t["x0"] + t["x1"]) / 2 <= x + w and y <= (t["y0"] + t["y1"]) / 2 <= y + h
                ]
                inside.sort(key=lambda i: (words[i]["line"], words[i]["x0"]))
                taken.update(inside)
                texts.append(" ".join(words[i]["text"] for i in inside))
                row_words += [words[i] for i in inside]
            if row_words:
                grid.append(texts)
                grid_lines.append(_to_line(row_words, shape))
        if len(grid) >= 2 and len(grid[0]) >= 2:  # otherwise it is just a box around text
            used |= taken
            grids.append(grid)
            lines += grid_lines
    return grids, lines, [t for i, t in enumerate(words) if i not in used]


def ocr_image(image: Image.Image):
    """Return (lines, tables, straightened image the boxes refer to, skew corrected)."""
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    angle = estimate_skew(gray)
    gray, rgb = rotate(gray, angle), rotate(rgb, angle)
    if noise_level(gray) > NOISY:
        gray = denoise(gray)
    gray = flatten_background(gray)

    # Tesseract tends to skip text enclosed by ruling lines, so paint them white.
    horizontal, vertical = grid_masks(gray)
    ruling = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((5, 5), np.uint8))
    words = _words(np.where(ruling > 0, 255, gray).astype(np.uint8))

    tables, table_lines, rest = _read_tables(words, table_cells(horizontal, vertical), gray.shape)
    lines = _lines(rest, gray.shape)
    for row in table_lines:  # slot each table row back in at its height on the page
        at = next((i for i, x in enumerate(lines) if x.box[1] > row.box[1]), len(lines))
        lines.insert(at, row)
    return lines, tables, Image.fromarray(rgb), angle
