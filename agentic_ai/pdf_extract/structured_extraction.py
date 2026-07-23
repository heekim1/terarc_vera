from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None

try:
    from .config import AIExtractConfig
    from .schemas import FigureAnalysis, TableAnalysis, StructuredExtraction
except ImportError:
    from config import AIExtractConfig
    from schemas import FigureAnalysis, TableAnalysis, StructuredExtraction


class StructuredExtractionLayer:
    def __init__(self, cfg: AIExtractConfig):
        self.cfg = cfg
        self.llm = None
        if cfg.extraction_provider == "openai" and cfg.openai_api_key and ChatOpenAI is not None:
            self.llm = ChatOpenAI(
                model=cfg.extraction_model,
                openai_api_key=cfg.openai_api_key,
                temperature=cfg.temperature,
            ).with_structured_output(StructuredExtraction, method="function_calling")

    def extract(
        self,
        full_text: str,
        figures: List[FigureAnalysis],
        tables: List[TableAnalysis],
    ) -> StructuredExtraction:
        if self.llm is None:
            return StructuredExtraction(narrative_summary="Structured extraction model not configured.")

        text = (full_text or "")[: self.cfg.max_text_chars]
        fig_summary = "\n".join(
            f"- {f.figure_id} ({f.figure_type}): {f.visual_summary}" for f in figures
        )
        table_summary = "\n".join(
            f"- {t.table_id} ({t.table_type}): {t.table_summary}" for t in tables
        )

        messages = [
            SystemMessage(
                content=(
                    "You extract structured biomedical trial information from posters/documents.\n"
                    "Populate fields only when supported by evidence. Do not hallucinate missing values.\n"
                    "Normalize endpoint names to common forms (OS, PFS, ORR, DOR, CR, PR) when applicable."
                )
            ),
            HumanMessage(
                content=(
                    "Document text:\n"
                    f"{text}\n\n"
                    "Figure summaries:\n"
                    f"{fig_summary}\n\n"
                    "Table summaries:\n"
                    f"{table_summary}\n\n"
                    "Return structured extraction."
                )
            ),
        ]
        return self.llm.invoke(messages)

