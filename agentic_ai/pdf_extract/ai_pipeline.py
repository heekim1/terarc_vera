import os
from dataclasses import asdict
from typing import Dict, List

from .config import AIExtractConfig, ExtractConfig as BaseExtractConfig
from .figure_analysis import FigureAnalysisLayer
from .table_analysis import TableAnalysisLayer
from .schemas import FigureAnalysis, TableAnalysis, PipelineOutput, StructuredExtraction
from .structured_extraction import StructuredExtractionLayer
from .extractor import extract_pdf_with_figure_context
from .writers import write_outputs as write_base_outputs


def _dump_model(model_obj):
    if hasattr(model_obj, "model_dump"):
        return model_obj.model_dump()
    return model_obj.dict()


def run_ai_extraction(
    pdf_path: str,
    cfg: AIExtractConfig,
    *,
    skip_base_extract: bool = False,
) -> Dict:
    """
    AI pipeline on top of base extraction:
    - Always produces base outputs: figures.json, extracted_text.md, images/
    - Optionally adds vision/structured outputs if provider enabled
    """
    base_out_dir = (
        os.path.join(cfg.out_dir, cfg.base_extract_subdir)
        if cfg.base_extract_subdir
        else cfg.out_dir
    )
    env_cap = os.getenv("PDF_TABLE_CROP_EXPAND_CAPTION", "").strip().lower()
    if env_cap in ("0", "false", "no", "off"):
        crop_expand = False
    elif env_cap in ("1", "true", "yes", "on"):
        crop_expand = True
    else:
        crop_expand = bool(getattr(cfg, "table_crop_expand_caption", True))
    base_cfg = BaseExtractConfig(
        out_dir=base_out_dir,
        zoom=cfg.zoom,
        enable_table_extraction=cfg.enable_table_extraction,
        table_parser_preference=cfg.table_parser_preference,
        table_max_per_page=cfg.table_max_per_page,
        table_include_in_markdown=cfg.table_include_in_markdown,
        table_crop_expand_caption=crop_expand,
    )
    figures, pages_md, tables = extract_pdf_with_figure_context(pdf_path, base_cfg)
    write_base_outputs(figures, pages_md, base_cfg, tables=tables)

    figure_layer = FigureAnalysisLayer(cfg)
    figure_analyses: List[FigureAnalysis] = []
    for idx, fig in enumerate(figures[: cfg.max_figures_analyzed], start=1):
        figure_id = f"fig_{idx:03d}"
        abs_img = os.path.join(base_out_dir, fig.image_file)
        try:
            analyzed = figure_layer.analyze(figure_id, fig.image_file, abs_img)
        except Exception as e:
            analyzed = FigureAnalysis(
                figure_id=figure_id,
                image_file=fig.image_file,
                figure_type="unknown",
                visual_summary=f"Figure analysis failed: {e}",
                confidence=0.0,
            )
        figure_analyses.append(analyzed)

    table_layer = TableAnalysisLayer(cfg)
    table_analyses: List[TableAnalysis] = []
    for idx, table in enumerate(tables[: cfg.max_tables_analyzed], start=1):
        table_id = f"tbl_{idx:03d}"
        image_file = (getattr(table, "image_file", "") or "").strip()
        if not image_file:
            continue
        abs_img = os.path.join(base_out_dir, image_file)
        try:
            analyzed_table = table_layer.analyze(table_id, image_file, abs_img)
        except Exception as e:
            analyzed_table = TableAnalysis(
                table_id=table_id,
                image_file=image_file,
                table_type="unknown",
                table_summary=f"Table analysis failed: {e}",
                confidence=0.0,
            )
        table_analyses.append(analyzed_table)

    full_text = "\n\n".join(p.markdown for p in pages_md)
    structured_layer = StructuredExtractionLayer(cfg)
    try:
        structured = structured_layer.extract(full_text, figure_analyses, table_analyses)
    except Exception as exc:
        structured = StructuredExtraction(
            narrative_summary=f"Structured extraction skipped: {exc}",
        )

    output = PipelineOutput(
        figure_analyses=figure_analyses,
        table_analyses=table_analyses,
        structured_extraction=structured,
    )
    return {
        "pipeline_output": _dump_model(output),
        "base_figures": [asdict(x) for x in figures],
        "base_pages": [asdict(x) for x in pages_md],
        "base_tables": [asdict(x) for x in tables],
    }
