import subprocess
import sys
import textwrap

from langchain_core.tools import tool

TIMEOUT_SECONDS = 10

# Boilerplate injected at the top of every generated script
_PREAMBLE = """
import json
import base64
import warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO

warnings.filterwarnings("ignore")

def _encode_current_figure() -> str:
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()
    plt.close()
    return f"IMAGE_B64:{img_b64}"
"""

_DATA_INJECTION = """
# Injected data from previous agents
_sql_json = {sql_json!r}
_rag_text = {rag_text!r}

sql_data = json.loads(_sql_json) if _sql_json else []
df = pd.DataFrame(sql_data) if sql_data else pd.DataFrame()
rag_text = _rag_text
"""


@tool
def execute_python(code: str, sql_json: str = "", rag_text: str = "") -> str:
    """Execute Python code for data analysis or chart generation.

    The following are pre-injected and ready to use:
    - df        : pandas DataFrame built from SQL agent output
    - sql_data  : raw list of dicts from SQL agent output
    - rag_text  : string output from RAG agent

    For charts: call _encode_current_figure() after plt.show() — it returns a base64 PNG string.
    Print all results you want returned (including the _encode_current_figure() call).

    Args:
        code: Python code to execute.
        sql_json: Raw JSON string from sql_agent_output (injected automatically by the agent node).
        rag_text: Text from rag_result (injected automatically by the agent node).
    """
    data_block = _DATA_INJECTION.format(
        sql_json=sql_json or "[]",
        rag_text=rag_text or "",
    )

    full_script = textwrap.dedent(_PREAMBLE) + data_block + "\n" + textwrap.dedent(code)

    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )

        output = proc.stdout.strip()
        errors = proc.stderr.strip()

        if proc.returncode != 0:
            return f"Execution error:\n{errors}"

        if errors:
            return f"{output}\n\nWarnings:\n{errors}"

        return output or "Code executed successfully with no output."

    except subprocess.TimeoutExpired:
        return f"Execution timed out after {TIMEOUT_SECONDS} seconds."
    except Exception as e:
        return f"Failed to execute code: {e}"
