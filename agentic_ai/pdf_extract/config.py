import os
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class AIExtractConfig:
    out_dir: str = "out"
    # Empty means base extraction writes directly into out_dir, e.g. out/images.
    base_extract_subdir: str = ""
    zoom: int = 2

    # Figure analysis (vision layer)
    figure_provider: str = "openai"  # "openai" | "none"
    figure_model: str = "gpt-4o"
    max_figures_analyzed: int = 20
    enable_chart_digitization: bool = True

    # Table analysis (vision layer)
    table_provider: str = "openai"  # "openai" | "none"
    table_model: str = "gpt-4o"
    max_tables_analyzed: int = 20

    # Structured extraction (text layer)
    extraction_provider: str = "openai"  # "openai" | "none"
    extraction_model: str = "gpt-4o"
    max_text_chars: int = 120000

    # Shared
    temperature: float = 0.0
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    # Optional table extraction (base layer)
    enable_table_extraction: bool = True
    table_parser_preference: str = "auto"  # auto | pymupdf | camelot | tabula
    table_max_per_page: int = 12
    table_include_in_markdown: bool = True
    table_crop_expand_caption: bool = True


@dataclass(frozen=True)
class ExtractConfig:
    """
    Base extractor config used by extract_pdf_with_figure_context.
    Kept alongside AIExtractConfig so pdf_extract is fully self-contained.
    """
    out_dir: str = "out"
    images_subdir: str = "images"
    zoom: int = 2
    above_blocks: int = 2
    below_blocks: int = 2
    caption_scan_blocks: int = 3
    caption_prefixes: Tuple[str, ...] = (
        "figure",
        "fig.",
        "fig ",
        "extended data fig",
        "table",
        "extended data table",
    )
    include_table_images: bool = True
    enable_table_extraction: bool = True
    table_parser_preference: str = "auto"  # auto | pymupdf | camelot | tabula
    table_max_per_page: int = 12
    table_include_in_markdown: bool = True
    # Include nearest "Table N" caption in raster crop (can mis-merge on dense proofs).
    table_crop_expand_caption: bool = True
    max_image_dim: int = 2000
    figures_json_name: str = "figures.json"
    tables_json_name: str = "tables.json"
    text_md_name: str = "extracted_text.md"

