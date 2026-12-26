"""OpenCV clean-up that runs before Tesseract."""
import cv2
import numpy as np


def estimate_skew(gray: np.ndarray, limit: float = 10.0) -> float:
    """Return the rotation (degrees) that makes the text lines horizontal.

    Projection profile method: when text is level, each row of pixels is either
    mostly ink or mostly blank, so the row sums change sharply from one row to
    the next. We try many angles and keep the one with the sharpest changes.
    """
    scale = 800 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    h, w = ink.shape

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        rows = cv2.warpAffine(ink, m, (w, h)).sum(axis=1, dtype=np.float64)
        return float(((rows[1:] - rows[:-1]) ** 2).sum())

    coarse = max(np.arange(-limit, limit + 0.1, 1.0), key=score)
    fine = max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=score)
    # Leave a page alone unless rotating it is clearly better.
    return round(float(fine), 2) if score(fine) > 1.05 * score(0.0) else 0.0


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.15:
        return image
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(
        image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Remove shadows: estimate the paper colour around each pixel, divide it out."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 31)
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]))
    return cv2.divide(gray, paper, scale=255)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(gray, 3)


def noise_level(gray: np.ndarray) -> float:
    """Typical difference between a pixel and its smoothed neighbourhood."""
    return float(np.median(cv2.absdiff(gray, cv2.medianBlur(gray, 5))))


def grid_masks(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find long horizontal and vertical ruling lines (table borders)."""
    ink = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (3, 3), 0), 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12,
    )
    # Keep only strokes much longer than any letter. Thickening each line sideways
    # first keeps it in one piece if it is still tilted by a fraction of a degree.
    # Gaps along the line are not joined, since that would also join up letters.
    length = max(gray.shape[1] // 28, 40)
    masks = []
    for thicken, keep in (((3, 1), (1, length)), ((1, 3), (length, 1))):
        thick = cv2.dilate(ink, np.ones(thicken, np.uint8))
        masks.append(cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones(keep, np.uint8)))
    return masks[0], masks[1]


def table_cells(horizontal: np.ndarray, vertical: np.ndarray) -> list[list[tuple]]:
    """Return tables as lists of cell rectangles (x, y, w, h)."""
    grid = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((5, 5), np.uint8))
    contours, tree = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    tables: dict[int, list[tuple]] = {}
    for contour, (_, _, _, parent) in zip(contours, tree[0] if tree is not None else []):
        x, y, w, h = cv2.boundingRect(contour)
        if parent >= 0 and w > 20 and h > 12:  # a hole inside the grid is a cell
            tables.setdefault(parent, []).append((x, y, w, h))
    return [cells for cells in tables.values() if len(cells) >= 4]
