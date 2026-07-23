import argparse
try:
    from .config import AIExtractConfig
    from .ai_pipeline import run_ai_extraction
    from .writers import write_ai_outputs
except ImportError:
    from config import AIExtractConfig
    from ai_pipeline import run_ai_extraction
    from writers import write_ai_outputs

def main() -> int:
    ap = argparse.ArgumentParser(
        description="AI-first PDF extraction with base figures/text outputs."
    )
    ap.add_argument("pdf", help="Input PDF path")
    ap.add_argument("--out", default="out", help="Output directory")
    ap.add_argument("--zoom", type=int, default=2, help="Render zoom for images")
    ap.add_argument("--figure-model", default="gpt-4o", help="Vision model for figure analysis")
    ap.add_argument("--table-model", default="gpt-4o", help="Vision model for table analysis")
    ap.add_argument("--extraction-model", default="gpt-4o", help="LLM model for structured extraction")
    ap.add_argument("--max-figures", type=int, default=20, help="Max figures sent to vision analysis")
    ap.add_argument("--max-tables", type=int, default=20, help="Max tables sent to vision analysis")
    ap.add_argument(
        "--disable-openai",
        action="store_true",
        help="Disable OpenAI calls (base extraction still runs and writes figures/text/images).",
    )
    args = ap.parse_args()

    cfg = AIExtractConfig(
        out_dir=args.out,
        zoom=args.zoom,
        figure_model=args.figure_model,
        table_model=args.table_model,
        extraction_model=args.extraction_model,
        max_figures_analyzed=args.max_figures,
        max_tables_analyzed=args.max_tables,
        figure_provider="none" if args.disable_openai else "openai",
        table_provider="none" if args.disable_openai else "openai",
        extraction_provider="none" if args.disable_openai else "openai",
    )
    result = run_ai_extraction(args.pdf, cfg)
    write_ai_outputs(result, cfg)
    print(f"✅ Extraction completed. Outputs written to: {cfg.out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())