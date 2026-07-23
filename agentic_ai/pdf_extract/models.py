from dataclasses import dataclass
from typing import Dict, List, Tuple

BBox = Tuple[float, float, float, float]

@dataclass
class TextBlock:
    bbox: BBox
    text: str
    block_type: int

@dataclass
class ImageContext:
    caption_guess: str
    text_above: str
    text_below: str

@dataclass
class FigureResult:
    page: int
    image_file: str
    bbox: BBox
    context: ImageContext


@dataclass
class TableResult:
    page: int
    bbox: BBox
    method: str
    markdown: str
    row_count: int
    col_count: int
    image_file: str = ""
    caption_guess: str = ""


@dataclass
class PageText:
    page: int
    markdown: str