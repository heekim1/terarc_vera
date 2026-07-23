from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class NumericPoint(BaseModel):
    label: str = ""
    x: Optional[float] = None
    y: Optional[float] = None
    unit: str = ""
    note: str = ""


class FigureAnalysis(BaseModel):
    figure_id: str
    image_file: str
    figure_type: str = Field(
        default="unknown",
        description="Example: survival_curve, bar_chart, line_plot, table, blot, microscopy, flow_cytometry, other",
    )
    visual_summary: str = ""
    key_findings: List[str] = []
    numeric_data: List[NumericPoint] = []
    confidence: float = 0.0


class TableMetric(BaseModel):
    label: str = ""
    value: str = ""
    unit: str = ""
    note: str = ""


class TableAnalysis(BaseModel):
    table_id: str
    image_file: str
    table_type: str = Field(
        default="unknown",
        description="Example: efficacy_table, safety_table, cox_table, baseline_table, unknown",
    )
    table_summary: str = ""
    key_rows: List[str] = []
    metrics: List[TableMetric] = []
    confidence: float = 0.0


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = ""
    authors: List[str] = Field(default_factory=list)
    conference: str = ""
    year: Optional[int] = None


class EndpointResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str = ""
    value: str = ""
    hazard_ratio: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    p_value: str = ""
    note: str = ""


class EfficacySafetyTableRow(BaseModel):
    """OpenAI structured output requires typed rows (not List[dict])."""

    model_config = ConfigDict(extra="forbid")

    label: str = ""
    value: str = ""
    arm: str = ""
    note: str = ""


class StructuredExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    indication: str = ""
    line_of_therapy: str = ""
    sample_size_n: Optional[int] = None
    key_endpoints: List[EndpointResult] = Field(default_factory=list)
    efficacy_table_rows: List[EfficacySafetyTableRow] = Field(default_factory=list)
    safety_table_rows: List[EfficacySafetyTableRow] = Field(default_factory=list)
    narrative_summary: str = ""


class PipelineOutput(BaseModel):
    figure_analyses: List[FigureAnalysis]
    table_analyses: List[TableAnalysis] = []
    structured_extraction: StructuredExtraction

