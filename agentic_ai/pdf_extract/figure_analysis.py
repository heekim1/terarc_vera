import base64
import mimetypes
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None

try:
    from .config import AIExtractConfig
    from .schemas import FigureAnalysis
except ImportError:
    from config import AIExtractConfig
    from schemas import FigureAnalysis


def _to_data_url(image_path: str) -> str:
    path = Path(image_path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class FigureAnalysisLayer:
    def __init__(self, cfg: AIExtractConfig):
        self.cfg = cfg
        self.llm = None
        if cfg.figure_provider == "openai" and cfg.openai_api_key and ChatOpenAI is not None:
            self.llm = ChatOpenAI(
                model=cfg.figure_model,
                openai_api_key=cfg.openai_api_key,
                temperature=cfg.temperature,
            ).with_structured_output(FigureAnalysis)

    def analyze(self, figure_id: str, image_file: str, abs_image_path: str) -> FigureAnalysis:
        # Fallback if no model/API key configured
        if self.llm is None:
            return FigureAnalysis(
                figure_id=figure_id,
                image_file=image_file,
                figure_type="unknown",
                visual_summary="Vision model not configured.",
                confidence=0.0,
            )

        data_url = _to_data_url(abs_image_path)
        messages = [
            SystemMessage(
                content=(
                    "You analyze biomedical figures from posters/papers.\n"
                    "Classify figure type, summarize visual evidence, and extract numeric values only when clearly visible.\n"
                    "If values are unclear, leave numeric_data empty rather than guessing.\n"
                    "Set confidence from 0.0 to 1.0."
                )
            ),
            HumanMessage(
                content=[
                    {"type": "text", "text": f"Analyze figure {figure_id}. Return structured output only."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]
            ),
        ]
        result = self.llm.invoke(messages)
        # Ensure identifiers are traceable even if model omits them.
        result.figure_id = figure_id
        result.image_file = image_file
        return result

