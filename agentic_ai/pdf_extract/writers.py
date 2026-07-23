import json
import os
import re
from typing import Dict, List, Tuple
from dataclasses import asdict

try:
    from .config import AIExtractConfig
except ImportError:
    from config import AIExtractConfig


def _cleanup_orphan_images(out_dir: str, figures: List, tables: List = None) -> None:
    img_dir = os.path.join(out_dir, "images")
    if not os.path.isdir(img_dir):
        return

    keep = set()
    for item in list(figures or []) + list(tables or []):
        image_file = getattr(item, "image_file", "") or ""
        if not image_file:
            continue
        keep.add(os.path.normpath(os.path.join(out_dir, image_file)))

    for name in os.listdir(img_dir):
        if not name.lower().endswith(".png"):
            continue
        abs_path = os.path.normpath(os.path.join(img_dir, name))
        if abs_path not in keep:
            try:
                os.remove(abs_path)
            except OSError:
                pass


def write_ai_outputs(result: Dict, cfg: AIExtractConfig) -> None:
    os.makedirs(cfg.out_dir, exist_ok=True)

    pipeline_path = os.path.join(cfg.out_dir, "pipeline_output.json")
    with open(pipeline_path, "w", encoding="utf-8") as f:
        json.dump(result.get("pipeline_output", {}), f, indent=2, ensure_ascii=False)

    figures_path = os.path.join(cfg.out_dir, "base_figures.json")
    with open(figures_path, "w", encoding="utf-8") as f:
        json.dump(result.get("base_figures", []), f, indent=2, ensure_ascii=False)

    pages_path = os.path.join(cfg.out_dir, "base_pages.json")
    with open(pages_path, "w", encoding="utf-8") as f:
        json.dump(result.get("base_pages", []), f, indent=2, ensure_ascii=False)


def write_outputs(figures: List, pages_md: List, cfg, tables: List = None) -> None:
    """
    Backward-compatible base writer for figures.json/extracted_text.md.
    """
    os.makedirs(cfg.out_dir, exist_ok=True)
    _cleanup_orphan_images(cfg.out_dir, figures, tables)
    fig_name = getattr(cfg, "figures_json_name", "figures.json")
    table_name = getattr(cfg, "tables_json_name", "tables.json")
    md_name = getattr(cfg, "text_md_name", "extracted_text.md")
    fig_path = os.path.join(cfg.out_dir, fig_name)
    with open(fig_path, "w", encoding="utf-8") as f:
        json.dump([asdict(x) for x in figures], f, indent=2, ensure_ascii=False)
    if tables is not None:
        table_path = os.path.join(cfg.out_dir, table_name)
        with open(table_path, "w", encoding="utf-8") as f:
            json.dump([asdict(x) for x in tables], f, indent=2, ensure_ascii=False)
    md_path = os.path.join(cfg.out_dir, md_name)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(getattr(p, "markdown", "") for p in pages_md))


def read_base_outputs(cfg) -> Tuple[List, List, List]:
    """
    Load figures + page markdown + tables already written under out_dir
    (e.g. after OCR fallback) so AI enrichment does not re-run PyMuPDF extract.
    """
    try:
        from .models import FigureResult, PageText, TableResult, ImageContext
    except ImportError:
        from models import FigureResult, PageText, TableResult, ImageContext

    out_dir = cfg.out_dir
    fig_name = getattr(cfg, "figures_json_name", "figures.json")
    table_name = getattr(cfg, "tables_json_name", "tables.json")
    md_name = getattr(cfg, "text_md_name", "extracted_text.md")

    figures: List = []
    fig_path = os.path.join(out_dir, fig_name)
    if os.path.isfile(fig_path):
        with open(fig_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for row in raw if isinstance(raw, list) else []:
            ctx = row.get("context") or {}
            figures.append(
                FigureResult(
                    page=int(row.get("page", 1)),
                    image_file=str(row.get("image_file", "")),
                    bbox=tuple(row.get("bbox", (0, 0, 0, 0))),
                    context=ImageContext(
                        caption_guess=str(ctx.get("caption_guess", "")),
                        text_above=str(ctx.get("text_above", "")),
                        text_below=str(ctx.get("text_below", "")),
                    ),
                )
            )

    pages_md: List = []
    md_path = os.path.join(out_dir, md_name)
    if os.path.isfile(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            body = f.read()
        if body.strip():
            if "## Page " in body:
                for part in re.split(r"\n(?=## Page \d+)", body):
                    part = part.strip()
                    if not part:
                        continue
                    m = re.match(r"## Page (\d+)", part)
                    page_num = int(m.group(1)) if m else len(pages_md) + 1
                    pages_md.append(PageText(page=page_num, markdown=part))
            else:
                pages_md.append(PageText(page=1, markdown=body))

    tables: List = []
    table_path = os.path.join(out_dir, table_name)
    if os.path.isfile(table_path):
        with open(table_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for row in raw if isinstance(raw, list) else []:
            tables.append(
                TableResult(
                    page=int(row.get("page", 1)),
                    bbox=tuple(row.get("bbox", (0, 0, 0, 0))),
                    method=str(row.get("method", "")),
                    markdown=str(row.get("markdown", "")),
                    row_count=int(row.get("row_count", 0)),
                    col_count=int(row.get("col_count", 0)),
                    image_file=str(row.get("image_file", "")),
                    caption_guess=str(row.get("caption_guess", "")),
                )
            )

    return figures, pages_md, tables