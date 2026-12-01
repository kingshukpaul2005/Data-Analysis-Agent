"""
app.py - Stage 5: Gradio chat UI wrapped around the agent loop

Setup (same folder as agent.py, tools.py, prompts.py, .env):
    pip install "gradio>=6,<7"
Run:
    python app.py
    then open http://127.0.0.1:7860

How it works
  * Each browser tab gets its OWN sandbox + agent (gr.State), so two tabs
    never share variables, files or chat history.
  * The agent loop runs in a background thread. The UI polls agent.messages
    and shows every tool call live as a collapsible "step" with its result.
  * Every answer ends with the stop reason, steps used, tool calls, tokens, time.
  * Plots saved to /home/user/data/plots appear in the chat and in the gallery.
  * "Download edited CSV" saves a NEW timestamped file in outputs/ - your
    original file is never written to.
  * The sandbox is killed when you start a new session or close the tab, and
    E2B kills it anyway after SANDBOX_TIMEOUT seconds without activity.

The server listens on 127.0.0.1 only and share=False: nobody else on the
network can reach it, and your API keys stay in .env on your machine.
"""

import threading
import time
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv
from e2b_code_interpreter import Sandbox

from agent import DEFAULT_CSV, DEFAULT_MODEL, MAX_STEPS, Agent
from prompts import PROMPTS
from tools import WORKDIR, SandboxTools

load_dotenv()

MODELS = [DEFAULT_MODEL, "openai/gpt-4o"]
PROMPT_CHOICES = [name for name, text in PROMPTS.items() if text]
DEFAULT_PROMPT = "v2" if "v2" in PROMPT_CHOICES else PROMPT_CHOICES[0]
MAX_UPLOAD_MB = 20
SANDBOX_TIMEOUT = 900          # seconds of inactivity before E2B kills the sandbox
POLL_SECONDS = 0.4
SHOW_RESULT_CHARS = 1500       # how much of each tool result to show in the UI

EXAMPLES = [
    "What is the sum of all the student costs without fees in Dhaka?",
    "What home division has the highest average student spending?",
    "Plot the average CGPA by home division as a bar chart.",
    "What percentage of students in each living style report depression?",
    "Add a column Age_group (18-20, 21-23, 24+) and show the count of each group.",
]


# ---------------------------------------------------------------------- #
# One session = one sandbox + one agent, owned by one browser tab
# ---------------------------------------------------------------------- #
class Session:
    def __init__(self, csv_path: str, model: str, prompt_key: str):
        self.csv_name = Path(csv_path).name
        self.model = model
        self.prompt_key = prompt_key
        self.plots: list[str] = []
        self.sandbox = Sandbox.create(timeout=SANDBOX_TIMEOUT)
        try:
            self.tools = SandboxTools(self.sandbox)
            self.tools.upload_csv(csv_path)
            system_prompt = PROMPTS[prompt_key]
            if self.csv_name != DEFAULT_CSV.name:
                # The v2 prompt describes the default dataset. Tell the model
                # when a different file is loaded so it inspects it first.
                system_prompt += (
                    f"\n\n## Session note\nIn this session the dataset is "
                    f"{WORKDIR}/{self.csv_name}, NOT the file described above. "
                    "The column list above does not apply: inspect this file's "
                    "columns and types before answering."
                )
            self.agent = Agent(self.tools, system_prompt, model=model, verbose=True)
        except Exception:
            self.sandbox.kill()
            raise

    def close(self) -> None:
        try:
            self.sandbox.kill()
        except Exception:
            pass


def _close_session(session) -> None:
    """Called by Gradio when the tab closes (gr.State delete_callback)."""
    if session is not None:
        session.close()


# ---------------------------------------------------------------------- #
# Formatting helpers
# ---------------------------------------------------------------------- #
def _trim(text: str, limit: int = SHOW_RESULT_CHARS) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + f"\n... [+{len(text) - limit} chars]"


def _format_call(fn: dict) -> str:
    import json
    name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        return f"```text\n{_trim(fn.get('arguments', ''))}\n```"
    if name == "run_python" and "code" in args:
        return f"```python\n{args['code']}\n```"
    return f"```json\n{_trim(json.dumps(args, indent=2))}\n```"


def _stop_line(res) -> str:
    icon = {"completed": "✅", "max_steps": "⚠️", "api_error": "❌", "empty_response": "❔"}
    return (f"{icon.get(res.stop_reason, '⏹')} **stop: {res.stop_reason}** · "
            f"steps {res.steps_used}/{MAX_STEPS} · {res.tool_calls} tool call(s) · "
            f"{res.prompt_tokens + res.completion_tokens:,} tokens · {res.seconds}s")


def _status(session, extra: str = "") -> str:
    if session is None:
        return "⚪ **No session.** Upload a CSV (or leave empty for the default dataset) and press **Start session**."
    text = (f"🟢 **Session ready**  \n"
            f"Dataset: `{session.csv_name}`  \n"
            f"Model: `{session.model}` · Prompt: `{session.prompt_key}` · Limit: {MAX_STEPS} steps/message  \n"
            f"Log: `{session.agent.log_path}`")
    return text + (f"  \n{extra}" if extra else "")


# ---------------------------------------------------------------------- #
# Event handlers
# ---------------------------------------------------------------------- #
def start_session(file_path, model, prompt_key, old_session):
    csv_path = Path(file_path) if file_path else DEFAULT_CSV
    if not csv_path.exists():
        raise gr.Error(f"CSV not found: {csv_path}. Upload one or put it at {DEFAULT_CSV}.")
    if csv_path.suffix.lower() != ".csv":
        raise gr.Error("Only .csv files are supported for now.")
    size_mb = csv_path.stat().st_size / 1_000_000
    if size_mb > MAX_UPLOAD_MB:
        raise gr.Error(f"File is {size_mb:.1f} MB; the limit is {MAX_UPLOAD_MB} MB.")
    try:
        shape = pd.read_csv(csv_path).shape
    except Exception as e:
        raise gr.Error(f"Could not read the CSV: {e}")

    gr.Info("Starting sandbox...")
    try:
        session = Session(str(csv_path), model, prompt_key)
    except Exception as e:
        raise gr.Error(f"Could not start the session: {e}")
    if old_session is not None:
        old_session.close()   # only after the new one is up

    status = _status(session, f"Rows × columns: {shape[0]:,} × {shape[1]}")
    return (session, [], status, [], None,
            gr.update(interactive=True, placeholder="Ask a question about the data..."),
            gr.update(interactive=True))


def respond(message, history, session):
    """Generator: streams tool steps into the chat while the agent runs."""
    history = list(history or [])
    message = (message or "").strip()
    if not message:
        yield history, gr.update(), gr.update(), gr.update()
        return
    if session is None:
        raise gr.Error("Press Start session first.")

    history.append({"role": "user", "content": message})
    yield history, gr.update(value="", interactive=False), gr.update(), gr.update()

    try:
        session.sandbox.set_timeout(SANDBOX_TIMEOUT)   # keep the sandbox alive
    except Exception:
        history.append({"role": "assistant", "content":
                        "❌ The sandbox has expired (no activity for a while). "
                        "Press **Start session** to begin a new one."})
        yield history, gr.update(interactive=True), _status(None), gr.update()
        return

    agent = session.agent
    pos = len(agent.messages)          # everything after this belongs to this turn
    box: dict = {}

    def worker():
        try:
            box["result"] = agent.run(message)
        except Exception as e:          # never let the thread die silently
            box["error"] = e

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    rows: dict[str, int] = {}          # tool_call_id -> index in history
    step = 0
    while thread.is_alive() or pos < len(agent.messages):
        changed = False
        msgs = agent.messages
        while pos < len(msgs):
            m = msgs[pos]
            pos += 1
            if m["role"] == "assistant" and m.get("tool_calls"):
                step += 1
                if m.get("content"):
                    history.append({"role": "assistant", "content": m["content"]})
                for call in m["tool_calls"]:
                    fn = call.get("function", {})
                    history.append({
                        "role": "assistant",
                        "content": _format_call(fn),
                        "metadata": {"title": f"🔧 {fn.get('name')} · step {step}/{MAX_STEPS}",
                                     "status": "pending"},
                    })
                    rows[call.get("id")] = len(history) - 1
                changed = True
            elif m["role"] == "tool":
                i = rows.get(m.get("tool_call_id"))
                if i is not None:
                    out = m.get("content", "")
                    failed = out.startswith(("ERROR", "STATUS: error"))
                    row = dict(history[i])
                    meta = dict(row["metadata"])
                    meta["status"] = "done"
                    if failed:
                        meta["title"] = meta["title"].replace("🔧", "❌")
                    row["metadata"] = meta
                    row["content"] += f"\n**Result**\n```text\n{_trim(out)}\n```"
                    history[i] = row
                    changed = True
            # final answers and the wrap-up notice are shown from the result below
        if changed:
            yield history, gr.update(), gr.update(), gr.update()
        time.sleep(POLL_SECONDS)

    if "error" in box:
        history.append({"role": "assistant", "content": f"❌ Unexpected error: `{box['error']}`"})
        yield history, gr.update(interactive=True), gr.update(), gr.update()
        return

    res = box["result"]
    history.append({"role": "assistant",
                    "content": f"{res.answer or '(no answer)'}\n\n---\n{_stop_line(res)}"})
    for path in res.plots:
        session.plots.append(path)
        history.append({"role": "assistant", "content": {"path": path}})
    yield (history, gr.update(interactive=True),
           _status(session, f"Last turn: {_stop_line(res)}"),
           list(session.plots))


def reset_chat(session):
    if session is not None:
        session.agent.reset()
    gr.Info("Chat history cleared. Kernel variables and file edits are kept.")
    return []


def download_csv(session):
    if session is None:
        raise gr.Error("No session to download from.")
    try:
        path = session.tools.download_file(session.csv_name)
    except Exception as e:
        raise gr.Error(f"Download failed: {e}")
    gr.Info(f"Saved {path}")
    return str(path)


# ---------------------------------------------------------------------- #
# Layout
# ---------------------------------------------------------------------- #
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Data Analysis Agent", fill_height=True) as demo:
        session = gr.State(None, delete_callback=_close_session)

        gr.Markdown("## 📊 Data Analysis Agent\nAsk questions about a CSV. "
                    "Python runs in an isolated E2B sandbox on a copy of your file.")

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                csv_file = gr.File(label="CSV file (empty = default dataset)",
                                   file_types=[".csv"], type="filepath")
                model = gr.Dropdown(MODELS, value=DEFAULT_MODEL, label="Model",
                                    allow_custom_value=True)
                prompt_key = gr.Dropdown(PROMPT_CHOICES, value=DEFAULT_PROMPT,
                                         label="System prompt version")
                start_btn = gr.Button("Start session", variant="primary")
                status = gr.Markdown(_status(None))
                with gr.Accordion("Data & plots", open=True):
                    download_btn = gr.Button("Download edited CSV", interactive=False)
                    download_file = gr.File(label="Edited copy", interactive=False)
                    gallery = gr.Gallery(label="Plots", columns=2, height=240)
                gr.Markdown("<sub>Data is sent to E2B and to the model provider via "
                            "OpenRouter. Use anonymised data only.</sub>")

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Chat", height=620, buttons=["copy"],
                                     placeholder="Start a session, then ask a question.")
                with gr.Row():
                    msg = gr.Textbox(show_label=False, scale=5, interactive=False,
                                     placeholder="Start a session first...")
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    reset_btn = gr.Button("Clear chat", scale=1)
                gr.Examples(EXAMPLES, inputs=msg, label="Example questions")

        start_btn.click(start_session, [csv_file, model, prompt_key, session],
                        [session, chatbot, status, gallery, download_file, msg, download_btn])
        for trigger in (msg.submit, send_btn.click):
            trigger(respond, [msg, chatbot, session], [chatbot, msg, status, gallery])
        reset_btn.click(reset_chat, session, chatbot)
        download_btn.click(download_csv, session, download_file)

    return demo


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)
    build_ui().queue(default_concurrency_limit=4).launch(
        server_name="127.0.0.1",          # this computer only
        share=False,                      # no public link
        allowed_paths=["outputs"],        # plots and downloads only
        blocked_paths=[".env"],           # never serve your keys
        theme=gr.themes.Soft(),
    )
