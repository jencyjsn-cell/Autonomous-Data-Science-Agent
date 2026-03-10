from typing import Literal,Optional
from pydantic import BaseModel, Field
import pandas as pd
from typing import TypedDict, Optional, List, Dict, Any


# ── LangGraph State ─────────────────────────

class AgentState(TypedDict, total=False):# user input
    message: Optional[str]
    document: Optional[str]

    # planning agent
    mode: Optional[Literal["chat", "visualization", "prediction"]]
    dataframe: Optional[pd.DataFrame]
    dataset_info: Optional[str]
    doc_error: Optional[str]

    intent: Optional[str]
    reason: Optional[str]

    # data analysis agent
    cleaned_df: Optional[pd.DataFrame]
    analysis_summary: Optional[str]
    analysis_json: Optional[Dict[str, Any]]
    analysis_error: Optional[str]

    # visualization agent
    viz_history: List[Dict[str, Any]]
    viz_image_path: Optional[str]
    viz_code: Optional[str]
    viz_error: Optional[str]
    viz_session_ended: Optional[bool]
    viz_execution_env: Optional[str]

    # ─────────────────────────────────────
    # training agent outputs
    # ─────────────────────────────────────

    trained_bundle: Optional[Dict[str, Any]]
    task_type: Optional[str]
    target_column: Optional[str]
    feature_names: Optional[List[str]]

    evaluation: Optional[Dict[str, Any]]
    voting_evaluation: Optional[Dict[str, Any]]
    all_model_scores: Optional[Dict[str, float]]
    best_model_name: Optional[str]

    training_summary: Optional[str]

    training_exec_env: Optional[str]
    training_error: Optional[str]
    chatting : Optional[str]

# ── Planner Structured Output ─────────────────

class structure_output_planing(BaseModel):

    mode: Literal["chat", "visualization", "prediction"] = Field(
        ...,
        description="decide whether the user wants chat, visualization, or prediction"
    )

    reason: str = Field(
        ...,
        description="short reason explaining the classification"
    )