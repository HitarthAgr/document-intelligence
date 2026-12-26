"""The plain data objects that move through the pipeline."""
from dataclasses import dataclass, field

from PIL import Image

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the page


@dataclass
class Line:
    text: str
    box: Box
    confidence: float = 100.0  # 100 for text read straight from the PDF


@dataclass
class Page:
    number: int  # starts at 1
    lines: list[Line]
    method: str  # "text layer" or "ocr"
    image: Image.Image  # small copy, for display and for the vision model
    tables: list[list[list[str]]] = field(default_factory=list)
    skew: float = 0.0  # degrees corrected before OCR

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def confidence(self) -> float:
        """Average confidence, weighted by line length."""
        chars = sum(len(line.text) for line in self.lines)
        if not chars:
            return 0.0
        return sum(line.confidence * len(line.text) for line in self.lines) / chars


@dataclass
class Document:
    name: str
    pages: list[Page]

    @property
    def text(self) -> str:
        return "\n\n".join(f"[Page {p.number}]\n{p.text}" for p in self.pages)


@dataclass
class Chunk:
    id: int
    doc: str
    page: int
    text: str
    lines: list[Line]
    kind: str = "text"  # or "table"
