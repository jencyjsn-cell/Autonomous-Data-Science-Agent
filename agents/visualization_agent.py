import pandas as pd
import subprocess
import tempfile
import textwrap
import json
import sys
import re
import os
import shutil
from datetime import datetime
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from state.state import AgentState

load_dotenv()

agent1_llm_api_key = os.getenv("optimizer_llm")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=agent1_llm_api_key,
    temperature=0
)

MAX_FIX_ATTEMPTS = 3
EXIT_COMMANDS    = {"exit", "quit", "stop", "done", "bye", "q"}
DOCKER_IMAGE     = "python:3.11-slim"


# ─────────────────────────────────────────────────────────────────────────────
# Docker helpers
# ─────────────────────────────────────────────────────────────────────────────

def _docker_available() -> bool:
    """Check whether Docker daemon is reachable."""
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True, timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False


def _ensure_docker_image():
    """Pull the sandbox image if not already present."""
    print(f"[VizAgent] Pulling Docker image '{DOCKER_IMAGE}' (once)…")
    subprocess.run(
        ["docker", "pull", DOCKER_IMAGE],
        capture_output=True, timeout=120
    )


def _run_in_docker(code: str, df_csv: str, host_output_dir: str) -> tuple[bool, str]:
    """
    Write code + dataset to a temp dir, mount into a Docker container,
    execute, and retrieve the output PNG.

    Container layout:
        /sandbox/script.py      ← generated visualization code
        /sandbox/data.csv       ← cleaned dataset
        /sandbox/output/        ← mapped to host_output_dir (PNG saved here)

    Returns (success: bool, logs: str)
    """
    # Create a temp workspace on the host
    workspace = tempfile.mkdtemp(prefix="viz_sandbox_")
    output_mount = os.path.join(workspace, "output")
    os.makedirs(output_mount, exist_ok=True)

    # Write dataset
    with open(os.path.join(workspace, "data.csv"), "w") as f:
        f.write(df_csv)

    # Build the full script (preamble + user code)
    preamble = textwrap.dedent("""\
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        import numpy as np
        import warnings
        warnings.filterwarnings('ignore')

        df = pd.read_csv('/sandbox/data.csv')
        OUTPUT_PATH = '/sandbox/output/visualization.png'
    """)
    full_script = preamble + "\n" + code

    with open(os.path.join(workspace, "script.py"), "w") as f:
        f.write(full_script)

    # Install command — pre-install libs then run script
    install_cmd = (
        "pip install matplotlib seaborn pandas numpy --quiet "
        "&& python /sandbox/script.py"
    )

    docker_cmd = [
        "docker", "run", "--rm",
        # "--network", "none",                          # no internet inside container
        "--memory", "512m",                           # memory cap
        "--cpus", "1",                                # CPU cap
        "-v", f"{workspace}:/sandbox",               # mount workspace
        DOCKER_IMAGE,
        "bash", "-c", install_cmd,
    ]

    try:
        result = subprocess.run(
            docker_cmd,
            capture_output=True, text=True, timeout=120
        )
        logs = (result.stdout + "\n" + result.stderr).strip()

        img_src  = os.path.join(output_mount, "visualization.png")
        img_dest = os.path.join(host_output_dir, "visualization.png")

        if result.returncode == 0 and os.path.exists(img_src):
            shutil.copy2(img_src, img_dest)
            shutil.rmtree(workspace, ignore_errors=True)
            return True, logs

        shutil.rmtree(workspace, ignore_errors=True)
        return False, logs or "Docker container exited with no output."

    except subprocess.TimeoutExpired:
        shutil.rmtree(workspace, ignore_errors=True)
        return False, "Docker execution timed out after 120 seconds."
    except Exception as e:
        shutil.rmtree(workspace, ignore_errors=True)
        return False, str(e)


def _run_local_fallback(code: str, df_csv: str, output_path: str) -> tuple[bool, str]:
    """Fallback: run code in a subprocess on the host (when Docker is unavailable)."""
    preamble = textwrap.dedent(f"""\
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        import numpy as np
        import io, warnings
        warnings.filterwarnings('ignore')

        df = pd.read_csv(io.StringIO({repr(df_csv)}))
        OUTPUT_PATH = {repr(output_path)}
    """)
    full_code = preamble + "\n" + code

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(full_code)
        tmp = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp],
            capture_output=True, text=True, timeout=60
        )
        os.unlink(tmp)
        if result.returncode != 0:
            return False, result.stderr.strip() or result.stdout.strip()
        return True, result.stdout.strip()
    except subprocess.TimeoutExpired:
        os.unlink(tmp)
        return False, "Local execution timed out."
    except Exception as e:
        return False, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Code extraction
# ─────────────────────────────────────────────────────────────────────────────

def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Main agent
# ─────────────────────────────────────────────────────────────────────────────

def visualization_agent(state: AgentState):
    """
    Visualization Agent — Interactive Docker-sandboxed loop.

    Continuously accepts visualization requests until the user types
    "exit" / "stop" / "quit" / "done".

    For each request
    ────────────────
    1. Build a conversation with Claude (includes dataset context)
    2. Claude generates matplotlib/seaborn code
    3. Code is executed inside a Docker container (no internet, memory capped)
    4. On success  → PNG path returned; user may ask for another chart
    5. On failure  → error fed back to Claude for self-correction
                     (up to MAX_FIX_ATTEMPTS per request)

    state keys IN:
        message          (str)           initial user message (first request)
        cleaned_df       (pd.DataFrame)  cleaned dataset from DataAnalysisAgent
        dataset_info     (str)           schema summary from PlanningAgent
        analysis_summary (str)           EDA narrative from DataAnalysisAgent
        analysis_json    (dict)          structured EDA stats

    state keys OUT:
        viz_history       (list[dict])   all requests + image paths + code + logs
        viz_image_path    (str|None)     last successfully generated PNG path
        viz_code          (str|None)     last working code
        viz_error         (str|None)     last error (None if last viz succeeded)
        viz_session_ended (bool)         True once user exits
        viz_execution_env (str)          "docker" or "local_fallback"
    """

    message          = state.get("message", "")
    cleaned_df       = state.get("cleaned_df")
    dataset_info     = state.get("dataset_info", "")
    analysis_summary = state.get("analysis_summary", "")
    analysis_json    = state.get("analysis_json", {})

    # ── Validate ──────────────────────────────────────────────────────────────
    if cleaned_df is None or not isinstance(cleaned_df, pd.DataFrame) or cleaned_df.empty:
        state.update({
            "viz_history"      : [],
            "viz_image_path"   : None,
            "viz_code"         : None,
            "viz_error"        : "No cleaned DataFrame in state. Run DataAnalysisAgent first.",
            "viz_session_ended": True,
            "viz_execution_env": None,
        })
        print("[VizAgent] ERROR: No cleaned DataFrame in state.")
        return state

    df_csv   = cleaned_df.to_csv(index=False)
    col_info = json.dumps(analysis_json.get("columns", {}), indent=2)
    num_stats= json.dumps(analysis_json.get("numeric_stats", {}), indent=2, default=str)

    # ── Docker check ──────────────────────────────────────────────────────────
    use_docker = _docker_available()
    exec_env   = "docker" if use_docker else "local_fallback"
    if use_docker:
        _ensure_docker_image()
        print("[VizAgent] Execution environment: Docker sandbox 🐳")
    else:
        print("[VizAgent] Docker not available — using local subprocess fallback.")

    # Persistent output directory for this session
    session_output_dir = os.path.join(os.getcwd(), "visualizations")
    os.makedirs(session_output_dir, exist_ok=True)

    # ── Claude system prompt ──────────────────────────────────────────────────
    system_prompt = """You are a Visualization Agent. Write Python code that creates
a clear, well-labeled data visualization using matplotlib and/or seaborn.

Rules (strictly follow):
- The DataFrame is already loaded as `df` — do NOT read any files
- The output path is already set as `OUTPUT_PATH`
- You MUST save the final figure: plt.savefig(OUTPUT_PATH, bbox_inches='tight', dpi=150)
- You MUST call plt.close() after saving
- Do NOT call plt.show()
- Apply: sns.set_theme(style='whitegrid')
- Add a descriptive title, axis labels, and a legend where appropriate
- Return ONLY the Python code inside a ```python block — no explanation, no prose
"""

    # ── Context block reused in every request ─────────────────────────────────
    dataset_context = f"""Dataset info:
{dataset_info}

Columns:
{col_info}

EDA summary:
{analysis_summary}

Numeric statistics:
{num_stats}"""

    # ── Session state ─────────────────────────────────────────────────────────
    viz_history = []
    viz_image_path = None
    viz_code       = None
    viz_error      = None

    # First request comes from state['message']; subsequent ones are typed interactively
    current_request = message
    request_num     = 0

    print("\n" + "═" * 60)
    print("  Visualization Agent — Interactive Session")
    print("  Type 'exit' / 'stop' / 'done' to end the session")
    print("═" * 60)

    while True:
        # ── Get user request ──────────────────────────────────────────────────
        if request_num == 0 and current_request.strip():
            user_query = current_request.strip()
        else:
            try:
                user_query = input("\n📊 Your visualization request: ").strip()
            except (EOFError, KeyboardInterrupt):
                user_query = "exit"

        if not user_query:
            continue

        if user_query.lower() in EXIT_COMMANDS:
            print("[VizAgent] Session ended by user.")
            break

        request_num += 1
        print(f"\n[VizAgent] Request #{request_num}: '{user_query}'")

        # ── Per-request output path ───────────────────────────────────────────
        ts          = datetime.now().strftime("%H%M%S")
        req_out_dir = os.path.join(session_output_dir, f"req_{request_num}_{ts}")
        os.makedirs(req_out_dir, exist_ok=True)
        output_path = os.path.join(req_out_dir, "visualization.png")

        # ── Inner fix loop ────────────────────────────────────────────────────
        conversation = []
        first_msg = (
            f"User visualization request: {user_query}\n\n"
            f"{dataset_context}\n\n"
            "Generate Python visualization code for this request."
        )
        conversation.append({"role": "user", "content": first_msg})

        req_success   = False
        req_code      = None
        req_error     = None
        req_logs      = []

        for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
            print(f"[VizAgent]   Attempt {attempt}/{MAX_FIX_ATTEMPTS} — generating code…")

            response = llm.invoke([
                {"role": "system", "content": system_prompt},
                *conversation
            ])

            assistant_text = response.content.strip()
            conversation.append({"role": "assistant", "content": assistant_text})

            code = _extract_code(assistant_text)
            print(f"[VizAgent]   Code ready ({len(code)} chars). Running in {exec_env}…")

            # ── Execute in Docker or local fallback ───────────────────────────
            if use_docker:
                success, logs = _run_in_docker(code, df_csv, req_out_dir)
            else:
                success, logs = _run_local_fallback(code, df_csv, output_path)

            req_logs.append({"attempt": attempt, "logs": logs})

            if success and os.path.exists(output_path):
                print(f"[VizAgent]   ✅ Saved → {output_path}")
                req_success    = True
                req_code       = code
                viz_image_path = output_path
                viz_code       = code
                viz_error      = None
                break
            else:
                req_error = logs or "Image file not created."
                print(f"[VizAgent]   ❌ Error: {req_error[:200]}")

                # Feed error back to Claude
                conversation.append({
                    "role"   : "user",
                    "content": (
                        f"The code raised an error:\n\n{req_error}\n\n"
                        "Fix the code. Reminders:\n"
                        "- df is already loaded\n"
                        "- save to OUTPUT_PATH\n"
                        "- call plt.close() after saving\n"
                        "Return ONLY the corrected code in a ```python block."
                    ),
                })

        if not req_success:
            viz_error = req_error
            print(f"[VizAgent] All {MAX_FIX_ATTEMPTS} attempts failed for this request.")

        # ── Log this request ──────────────────────────────────────────────────
        viz_history.append({
            "request_num"  : request_num,
            "user_query"   : user_query,
            "success"      : req_success,
            "image_path"   : output_path if req_success else None,
            "code"         : req_code,
            "error"        : req_error if not req_success else None,
            "execution_logs": req_logs,
            "timestamp"    : datetime.now().isoformat(),
        })

        if req_success:
            print(f"[VizAgent] 🖼  Image ready: {output_path}")
        else:
            print(f"[VizAgent] ⚠️  Could not generate visualization. Try rephrasing.")

    # ── Store everything into state & return as-is ────────────────────────────
    state["viz_history"]       = viz_history
    state["viz_image_path"]    = viz_image_path
    state["viz_code"]          = viz_code
    state["viz_error"]         = viz_error
    state["viz_session_ended"] = True
    state["viz_execution_env"] = exec_env

    print(f"\n[VizAgent] Session complete — {len(viz_history)} request(s) processed.")
    print(f"[VizAgent] Output directory: {session_output_dir}")
    return state
