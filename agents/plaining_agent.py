from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from state.state import AgentState, structure_output_planing
import pandas as pd
import io

load_dotenv()

agent1_llm_api_key = os.getenv("agent3_llm")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=agent1_llm_api_key,
    temperature=0
).with_structured_output(structure_output_planing)


def planning_agent(state: AgentState) -> AgentState:

    message  = state.get("message", "")
    document = state.get("document")

    df = None
    dataset_info = ""
    doc_error = None

    # ── 1. Load & validate CSV ─────────────────────────
    if document is not None:
        try:
            if isinstance(document, bytes):
                df = pd.read_csv(io.BytesIO(document))

            elif isinstance(document, str):

                # check if it is a file path
                if os.path.exists(document):
                    df = pd.read_csv(document)

                else:
                    df = pd.read_csv(io.StringIO(document))

            else:
                raise ValueError(f"Unsupported document type: {type(document)}")

            if df.empty:
                raise ValueError("Dataset is empty")

            dataset_info = (
                f"Columns: {list(df.columns)}\n"
                f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
                f"Dtypes:\n{df.dtypes.to_string()}\n"
                f"Sample:\n{df.head(3).to_string()}"
            )

            print(f"[PlanningAgent] Dataset loaded successfully: {df.shape}")

        except Exception as exc:

            doc_error = str(exc)
            dataset_info = f"Dataset validation failed: {exc}"

            print(f"[PlanningAgent] Document error: {exc}")

    # store dataset in state
    state["dataframe"] = df.to_csv(index=False) if df is not None else None
    state["dataset_info"] = dataset_info
    state["doc_error"] = doc_error

    # ── 2. Intent Classification ───────────────────────
    prompt = f"""
You are a Planning Agent.

Your ONLY job is to classify the user's intent.

Return JSON with:
mode: chat | visualization | prediction
reason: short explanation

User message:
{message}

Dataset info:
{dataset_info}
"""

    response = llm.invoke(prompt)

    # store intent into state
    state["mode"] = response.mode
    state["reason"] = response.reason

    return state