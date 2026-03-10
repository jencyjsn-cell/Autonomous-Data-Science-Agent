import pandas as pd
import numpy as np
import json
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from state.state import AgentState
load_dotenv()

agent1_llm_api_key = os.getenv("agent2_llm")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=agent1_llm_api_key,
    temperature=0
)


def data_analysis_agent(state: AgentState)-> AgentState:
    """
    Data Analysis Agent:
    1. Reads the DataFrame from state['dataframe']
    2. Cleans the dataset (NaN, duplicates, dtypes)
    3. Performs exploratory analysis (stats, outliers, column types)
    4. Stores cleaned DataFrame + analysis summary back into state

    state keys IN:
        - 'dataframe'    (pd.DataFrame) : loaded by Planning Agent
        - 'message'      (str)          : original user message

    state keys OUT (added):
        - 'cleaned_df'       (pd.DataFrame) : cleaned dataset
        - 'analysis_summary' (str)          : human-readable EDA report
        - 'analysis_json'    (dict)         : structured analysis data
        - 'analysis_error'   (str | None)   : error if something went wrong
    """

    # df           = state.get("dataframe")
    import io

    data = state.get("dataframe")
    df = None

    if isinstance(data, str):
        df = pd.read_csv(io.StringIO(data))
    elif isinstance(data, pd.DataFrame):
        df = data
#nkjhg

    message      = state.get("message", "")
    analysis_error = None

    # ── 1. Validate DataFrame exists ─────────────────────────────────────────
    if df is None or not isinstance(df, pd.DataFrame):
        state["cleaned_df"]       = None
        state["analysis_summary"] = ""
        state["analysis_json"]    = {}
        state["analysis_error"]   = "No DataFrame found in state. Run Planning Agent first."
        print("[DataAnalysisAgent] ERROR: No DataFrame in state.")
        return state

    if df.empty:
        state["cleaned_df"]       = df
        state["analysis_summary"] = ""
        state["analysis_json"]    = {}
        state["analysis_error"]   = "DataFrame is empty. Nothing to analyze."
        print("[DataAnalysisAgent] ERROR: DataFrame is empty.")
        return state

    print(f"[DataAnalysisAgent] Starting analysis — original shape={df.shape}")

    # ── 2. Clean the dataset ──────────────────────────────────────────────────
    cleaned = df.copy()
    cleaning_log = []

    # 2a. Remove fully duplicate rows
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    removed_dupes = before - len(cleaned)
    if removed_dupes:
        cleaning_log.append(f"Removed {removed_dupes} duplicate row(s).")

    # 2b. Fix dtypes — coerce columns that look numeric but are stored as object
    for col in cleaned.select_dtypes(include="object").columns:
        converted = pd.to_numeric(cleaned[col], errors="coerce")
        # Only apply if at least 80% of non-null values converted successfully
        non_null = cleaned[col].notna().sum()
        if non_null > 0 and converted.notna().sum() / non_null >= 0.8:
            cleaned[col] = converted
            cleaning_log.append(f"Converted column '{col}' to numeric.")

    # 2c. Handle missing values
    missing_before = cleaned.isnull().sum()
    total_missing  = int(missing_before.sum())

    for col in cleaned.columns:
        null_count = int(cleaned[col].isnull().sum())
        if null_count == 0:
            continue
        pct = null_count / len(cleaned)

        if pct > 0.5:
            # Drop column if more than 50% missing
            cleaned.drop(columns=[col], inplace=True)
            cleaning_log.append(
                f"Dropped column '{col}' — {null_count} missing values ({pct:.0%})."
            )
        elif cleaned[col].dtype in [np.float64, np.int64, float, int]:
            # Fill numeric with median
            median_val = cleaned[col].median()
            cleaned[col].fillna(median_val, inplace=True)
            cleaning_log.append(
                f"Filled {null_count} NaN(s) in '{col}' with median ({median_val:.2f})."
            )
        else:
            # Fill categorical with mode
            mode_val = cleaned[col].mode()
            fill_val = mode_val[0] if len(mode_val) else "Unknown"
            cleaned[col].fillna(fill_val, inplace=True)
            cleaning_log.append(
                f"Filled {null_count} NaN(s) in '{col}' with mode ('{fill_val}')."
            )

    if not cleaning_log:
        cleaning_log.append("Dataset was already clean — no issues found.")

    print(f"[DataAnalysisAgent] Cleaning done — cleaned shape={cleaned.shape}")

    # ── 3. Exploratory Data Analysis ─────────────────────────────────────────
    num_cols  = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols  = cleaned.select_dtypes(include=["object", "category"]).columns.tolist()
    bool_cols = cleaned.select_dtypes(include="bool").columns.tolist()

    # Summary statistics for numeric columns
    num_stats = {}
    if num_cols:
        desc = cleaned[num_cols].describe().round(3)
        num_stats = desc.to_dict()

    # Outlier detection via IQR for numeric columns
    outlier_info = {}
    for col in num_cols:
        Q1  = cleaned[col].quantile(0.25)
        Q3  = cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        n_outliers = int(((cleaned[col] < Q1 - 1.5 * IQR) | (cleaned[col] > Q3 + 1.5 * IQR)).sum())
        if n_outliers:
            outlier_info[col] = n_outliers

    # Categorical value counts (top 5)
    cat_info = {}
    for col in cat_cols:
        cat_info[col] = cleaned[col].value_counts().head(5).to_dict()

    # Correlation matrix for numeric cols
    correlation = {}
    if len(num_cols) >= 2:
        corr_matrix = cleaned[num_cols].corr().round(3)
        correlation = corr_matrix.to_dict()

    # Build structured analysis dict
    analysis_json = {
        "shape": {"rows": int(cleaned.shape[0]), "columns": int(cleaned.shape[1])},
        "columns": {
            "numerical"   : num_cols,
            "categorical" : cat_cols,
            "boolean"     : bool_cols,
        },
        "missing_values_before_cleaning": {
            col: int(v) for col, v in missing_before.items() if v > 0
        },
        "total_missing_before": total_missing,
        "duplicates_removed"  : removed_dupes,
        "cleaning_steps"      : cleaning_log,
        "numeric_stats"       : num_stats,
        "outliers_detected"   : outlier_info,
        "categorical_counts"  : cat_info,
        "correlation"         : correlation,
    }

    # ── 4. Generate human-readable summary via Claude ─────────────────────────
    system_prompt = """You are a Data Analysis Agent. Given structured EDA results as JSON,
write a clear, concise analysis report in plain English. Cover:
1. Dataset overview (shape, column types)
2. Cleaning actions taken
3. Key statistics and patterns in numeric columns
4. Categorical column insights
5. Outliers detected
6. Notable correlations
7. Any data quality concerns

Be direct and informative. No markdown headers needed — use short paragraphs."""

    user_prompt = (
        f"User question: {message}\n\n"
        f"EDA results:\n{json.dumps(analysis_json, indent=2, default=str)[:8000]}"
    )

    response = llm.invoke([
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
])
    analysis_summary = response.content.strip()
    print(f"[DataAnalysisAgent] Summary generated ({len(analysis_summary)} chars).")

    # ── 5. Store everything back into state & return as-is ───────────────────
    # state["cleaned_df"]       = cleaned

    # state["cleaned_df"] = cleaned.to_csv(index=False)
    # mode = result.get("mode")
    mode = state.get("mode")

    if mode == "prediction":
        state["cleaned_df"] = cleaned.to_csv(index=False)

    elif mode == "visualization":
        state["cleaned_df"]       = cleaned

    else:
        print("⚠️ Unknown mode")



    #bhj
    state["analysis_summary"] = analysis_summary
    state["analysis_json"]    = analysis_json
    state["analysis_error"]   = analysis_error

    return state
