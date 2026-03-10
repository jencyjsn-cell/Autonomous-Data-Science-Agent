import pandas as pd
import json
import pickle
import subprocess
import tempfile
import textwrap
import os
import re
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from state.state import AgentState

apikey = os.getenv("combine_llm")
apikey1 = os.getenv("evauate_llm1")

llm1 = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=apikey,
    temperature=0
)

llm2 = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=apikey,
    temperature=0
)


MAX_FIX_ATTEMPTS = 3
DOCKER_IMAGE     = "python:3.11-slim"


# ─────────────────────────────────────────────────────────────────────────────
# Docker helpers
# ─────────────────────────────────────────────────────────────────────────────

def _docker_available() -> bool:
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=10)
        return result.returncode == 0
    except Exception:
        return False


def _ensure_image():
    print(f"[TrainingAgent] Pulling Docker image '{DOCKER_IMAGE}'…")
    subprocess.run(["docker", "pull", DOCKER_IMAGE], capture_output=True, timeout=120)


def _run_in_docker(script: str, workspace: str) -> tuple[bool, str]:
    """
    Mount workspace into container, install deps, run script.
    workspace layout:
        data.csv        ← cleaned dataset
        train.py        ← generated training script
        output/         ← results.json + model.pkl written here
    """
    install_cmd = (
        "pip install scikit-learn pandas numpy --quiet "
        "&& python /sandbox/train.py"
    )
    docker_cmd = [
        "docker", "run", "--rm",
        # "--network", "none",
        "--memory", "1g",
        "--cpus", "2",
        "-v", f"{workspace}:/sandbox",
        DOCKER_IMAGE,
        "bash", "-c", install_cmd,
    ]
    try:
        result = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=300)
        logs = (result.stdout + "\n" + result.stderr).strip()
        return result.returncode == 0, logs
    except subprocess.TimeoutExpired:
        return False, "Docker execution timed out after 300 seconds."
    except Exception as e:
        return False, str(e)


def _run_local(script: str, workspace: str) -> tuple[bool, str]:
    """Fallback: run training script in a subprocess on the host."""
    import sys
    script_path = os.path.join(workspace, "train.py")
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True, text=True, timeout=300,
            cwd=workspace
        )
        logs = (result.stdout + "\n" + result.stderr).strip()
        return result.returncode == 0, logs
    except subprocess.TimeoutExpired:
        return False, "Local execution timed out after 300 seconds."
    except Exception as e:
        return False, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Code helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _build_training_script(target_col: str, task_hint: str) -> str:
    """
    Return a complete, self-contained training script.
    The script reads /sandbox/data.csv, trains ensemble models,
    evaluates them, pickles the best model + voting ensemble,
    and writes /sandbox/output/results.json + /sandbox/output/model.pkl
    """
    return textwrap.dedent(f"""
import pandas as pd
import numpy as np
import json, pickle, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import LabelEncoder, StandardScaler
from sklearn.ensemble         import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    VotingClassifier, VotingRegressor,
)
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
)
import os

OUTPUT_DIR  = "/sandbox/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────
df         = pd.read_csv("/sandbox/data.csv")
target_col = {repr(target_col)}

# ── Determine task ─────────────────────────────────────────────────────────
y_raw = df[target_col]
if y_raw.dtype == object or y_raw.dtype.name == "bool" or y_raw.nunique() <= 15:
    task = "classification"
else:
    task = "regression"
print(f"Task: {{task}}, Target: {{target_col}}")

# ── Preprocess ─────────────────────────────────────────────────────────────
data     = df.copy()
encoders = {{}}

if data[target_col].dtype == object or data[target_col].dtype.name == "bool":
    le = LabelEncoder()
    data[target_col] = le.fit_transform(data[target_col].astype(str))
    encoders["__target__"] = le

for col in data.select_dtypes(include="object").columns:
    if col == target_col:
        continue
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    encoders[col] = le

X              = data.drop(columns=[target_col])
y              = data[target_col]
feature_names  = list(X.columns)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Train={{X_train.shape}}, Test={{X_test.shape}}")

# ── Train ensemble models ──────────────────────────────────────────────────
if task == "classification":
    models = {{
        "RandomForest"    : RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, random_state=42),
        "ExtraTrees"      : ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }}
else:
    models = {{
        "RandomForest"    : RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=150, random_state=42),
        "ExtraTrees"      : ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }}

trained = {{}}
scores  = {{}}

for name, model in models.items():
    print(f"Training {{name}}…")
    model.fit(X_train, y_train)
    trained[name] = model
    if task == "classification":
        scores[name] = float(accuracy_score(y_test, model.predict(X_test)))
    else:
        scores[name] = float(r2_score(y_test, model.predict(X_test)))
    print(f"  {{name}}: {{scores[name]:.4f}}")

# ── Best model ─────────────────────────────────────────────────────────────
best_name  = max(scores, key=lambda n: scores[n])
best_model = trained[best_name]

# ── Voting ensemble ────────────────────────────────────────────────────────
est_list = list(trained.items())
if task == "classification":
    voting = VotingClassifier(estimators=est_list, voting="soft", n_jobs=-1)
else:
    voting = VotingRegressor(estimators=est_list, n_jobs=-1)
voting.fit(X_train, y_train)

# ── Evaluate best + voting ─────────────────────────────────────────────────
def evaluate(model, name):
    y_pred = model.predict(X_test)
    if task == "classification":
        imp = dict(sorted(
            zip(feature_names, model.feature_importances_.tolist()
                if hasattr(model, "feature_importances_") else [0]*len(feature_names)),
            key=lambda x: x[1], reverse=True
        )[:10])
        return {{
            "model"          : name,
            "task"           : task,
            "accuracy"       : round(float(accuracy_score(y_test, y_pred)), 4),
            "report"         : classification_report(y_test, y_pred, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "feature_importances": imp,
        }}
    else:
        imp = dict(sorted(
            zip(feature_names, model.feature_importances_.tolist()
                if hasattr(model, "feature_importances_") else [0]*len(feature_names)),
            key=lambda x: x[1], reverse=True
        )[:10])
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        return {{
            "model"          : name,
            "task"           : task,
            "r2_score"       : round(float(r2_score(y_test, y_pred)), 4),
            "mae"            : round(float(mean_absolute_error(y_test, y_pred)), 4),
            "rmse"           : round(rmse, 4),
            "feature_importances": imp,
        }}

best_eval   = evaluate(best_model, best_name)
voting_eval = evaluate(voting, "VotingEnsemble")

# ── Pickle artefacts ───────────────────────────────────────────────────────
bundle = {{
    "best_model"   : best_model,
    "voting_model" : voting,
    "scaler"       : scaler,
    "encoders"     : encoders,
    "feature_names": feature_names,
    "target_column": target_col,
    "task"         : task,
}}
with open(os.path.join(OUTPUT_DIR, "model.pkl"), "wb") as f:
    pickle.dump(bundle, f)

# ── Write results JSON ─────────────────────────────────────────────────────
results = {{
    "task"           : task,
    "target_column"  : target_col,
    "feature_names"  : feature_names,
    "train_rows"     : int(X_train.shape[0]),
    "test_rows"      : int(X_test.shape[0]),
    "all_scores"     : scores,
    "best_model_name": best_name,
    "evaluation"     : best_eval,
    "voting_evaluation": voting_eval,
}}
with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)

print("Training complete.")
print(f"Best model : {{best_name}} → {{scores[best_name]:.4f}}")
print(f"Voting     → {{list(voting_eval.values())[2]:.4f}}")
""")


# ─────────────────────────────────────────────────────────────────────────────
# Target detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_target(df: pd.DataFrame, message: str, llm1) -> str:
    col_info = {col: str(df[col].dtype) for col in df.columns}
    sample   = df.head(5).to_dict(orient="records")

    prompt = f"""You are a data science expert. Given dataset columns, their dtypes,
a data sample, and the user request, return the single best target column for ML.

User request: {message}
Columns + dtypes: {json.dumps(col_info)}
Sample rows: {json.dumps(sample, default=str)}

Rules:
- Pick the column the user most likely wants to predict.
- Never pick an ID-like column (all unique integers).
- Return ONLY the exact column name — no quotes, no explanation.
"""
    response = llm1.invoke(prompt)
    return response.content.strip()


# Main agent

def training_agent(state: AgentState) :
    """
    Training Agent — Docker-sandboxed ensemble ML training.

    Workflow:
    1. Read cleaned_df from state
    2. Claude detects the best target column
    3. Generate a complete training script
    4. Execute it inside a Docker container (or local fallback)
    5. Self-correct up to MAX_FIX_ATTEMPTS if execution fails
    6. Load results.json + model.pkl from container output
    7. Generate Claude training report
    8. Store everything back into state

    state keys IN:
        cleaned_df       (pd.DataFrame)
        message          (str)
        analysis_summary (str)
        dataset_info     (str)

    state keys OUT:
        trained_bundle       (dict)   best_model, voting_model, scaler, encoders …
        task_type            (str)
        target_column        (str)
        feature_names        (list)
        evaluation           (dict)
        voting_evaluation    (dict)
        all_model_scores     (dict)
        training_summary     (str)
        training_exec_env    (str)    "docker" | "local_fallback"
        training_error       (str|None)
    """

    # cleaned_df       = state.get("cleaned_df")
    import io

    cleaned_df = state.get("cleaned_df")

    # Convert CSV string → DataFrame
    if isinstance(cleaned_df, str):
        try:
            cleaned_df = pd.read_csv(io.StringIO(cleaned_df))
            print(f"[TrainingAgent] Converted CSV string → DataFrame {cleaned_df.shape}")
        except Exception as e:
            return _fail(f"Failed to parse cleaned_df CSV: {e}")


    #
    message          = state.get("message", "")
    analysis_summary = state.get("analysis_summary", "")

    def _fail(reason):
        state.update({
            "trained_bundle": None, "task_type": None,
            "target_column": None, "feature_names": [],
            "evaluation": {}, "voting_evaluation": {},
            "all_model_scores": {}, "training_summary": "",
            "training_exec_env": None, "training_error": reason,
        })
        print(f"[TrainingAgent] FAIL: {reason}")
        return state

    # ── 1. Validate ───────────────────────────────────────────────────────────
    if cleaned_df is None or not isinstance(cleaned_df, pd.DataFrame) or cleaned_df.empty:
        return _fail("No cleaned DataFrame in state. Run DataAnalysisAgent first.")

    print(f"[TrainingAgent] Dataset shape: {cleaned_df.shape}")

    # ── 2. Detect target column ───────────────────────────────────────────────
    try:
        target_col = _detect_target(cleaned_df, message, llm1)
        if target_col not in cleaned_df.columns:
            target_col = cleaned_df.columns[-1]
            print(f"[TrainingAgent] Falling back to last column: '{target_col}'")
        else:
            print(f"[TrainingAgent] Target column: '{target_col}'")
    except Exception as e:
        target_col = cleaned_df.columns[-1]
        print(f"[TrainingAgent] Target detection error ({e}) — using '{target_col}'")

    # ── 3. Set up workspace & Docker ─────────────────────────────────────────
    use_docker = _docker_available()
    exec_env   = "docker" if use_docker else "local_fallback"
    if use_docker:
        _ensure_image()
        print("[TrainingAgent] Execution environment: Docker sandbox 🐳")
    else:
        print("[TrainingAgent] Docker unavailable — using local subprocess fallback.")

    workspace  = tempfile.mkdtemp(prefix="training_sandbox_")
    output_dir = os.path.join(workspace, "output")
    os.makedirs(output_dir, exist_ok=True)

    # Write dataset once
    cleaned_df.to_csv(os.path.join(workspace, "data.csv"), index=False)

    # ── 4. Generate + execute training script (with self-correction loop) ─────
    conversation = []
    script       = _build_training_script(target_col, "auto")
    success      = False
    last_error   = None
    exec_logs    = []

    for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
        print(f"[TrainingAgent] Attempt {attempt}/{MAX_FIX_ATTEMPTS} — executing…")

        # Write script to workspace
        with open(os.path.join(workspace, "train.py"), "w", encoding="utf-8") as f:
            f.write(script)

        # Execute
        if use_docker:
            ok, logs = _run_in_docker(script, workspace)
        else:
            ok, logs = _run_local(script, workspace)

        exec_logs.append({"attempt": attempt, "logs": logs[:2000]})

        results_path = os.path.join(output_dir, "results.json")
        model_path   = os.path.join(output_dir, "model.pkl")

        if ok and os.path.exists(results_path) and os.path.exists(model_path):
            print(f"[TrainingAgent] ✅ Training succeeded on attempt {attempt}")
            success = True
            break

        last_error = logs or "Output files not created."
        print(f"[TrainingAgent] ❌ Attempt {attempt} failed:\n{last_error[:400]}")

        # Ask Claude to fix the script
        if attempt < MAX_FIX_ATTEMPTS:
            if not conversation:
                conversation.append({
                    "role"   : "user",
                    "content": (
                        f"The following training script failed with an error.\n\n"
                        f"Script:\n```python\n{script}\n```\n\n"
                        f"Error:\n{last_error}\n\n"
                        "Please fix the script. Keep all the same logic. "
                        "Return ONLY the corrected script in a ```python block."
                    )
                })
            else:
                conversation.append({
                    "role"   : "user",
                    "content": (
                        f"Still failing:\n{last_error}\n\n"
                        "Fix again. Return ONLY the corrected script in a ```python block."
                    )
                })

            response = llm2.invoke([
                HumanMessage(content=conversation[-1]["content"])
            ])

            fixed_text = response.content
            conversation.append({"role": "assistant", "content": fixed_text})
            script = _extract_code(fixed_text)

    if not success:
        import shutil
        shutil.rmtree(workspace, ignore_errors=True)
        return _fail(f"Training failed after {MAX_FIX_ATTEMPTS} attempts. Last error: {last_error}")

    # ── 5. Load results from container output ─────────────────────────────────
    with open(results_path) as f:
        results = json.load(f)

    with open(model_path, "rb") as f:
        trained_bundle = pickle.load(f)

    print(f"[TrainingAgent] Best model : {results['best_model_name']} "
          f"→ score={list(results['all_scores'].values())}")

    # ── 6. Claude training report ─────────────────────────────────────────────
    report_prompt = f"""You are a machine learning expert. Write a concise training report
in plain English covering:
1. Problem type and target column
2. Dataset size and features used
3. All model scores comparison
4. Best model performance and key metrics
5. Voting ensemble performance
6. Top feature importances
7. Recommendations

Training results:
{json.dumps(results, indent=2, default=str)}

EDA context: {analysis_summary[:400]}

Be direct. No markdown headers needed."""

    try:
        res = llm2.invoke([
            HumanMessage(content=report_prompt)
        ])
        training_summary = res.content
    except Exception as e:
        training_summary = f"Report generation failed: {e}"

    import shutil
    shutil.rmtree(workspace, ignore_errors=True)

    # ── 7. Store into state & return as-is ───────────────────────────────────
    state["trained_bundle"]    = trained_bundle   # dict with best_model, voting_model, scaler, encoders …
    state["task_type"]         = results["task"]
    state["target_column"]     = results["target_column"]
    state["feature_names"]     = results["feature_names"]
    state["evaluation"]        = results["evaluation"]
    state["voting_evaluation"] = results["voting_evaluation"]
    state["all_model_scores"]  = results["all_scores"]
    state["best_model_name"]   = results["best_model_name"]
    state["training_summary"]  = training_summary
    state["training_exec_env"] = exec_env
    state["training_error"]    = None

    print(f"[TrainingAgent] Done. Summary generated.")
    return state

