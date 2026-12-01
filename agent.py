"""
agent.py - Stage 4: the agent loop, with a terminal chat for testing

One "step" = one call to the LLM. If the model asks for several tools in the
same response, they all run within that step. Limit: MAX_STEPS per user message.

Every run ends with a visible stop reason:
    completed       model gave a final answer with no further tool calls
    max_steps       step limit hit; a wrap-up call (no tools allowed) reports
                    what was found and what is unfinished
    api_error       OpenRouter failed after retries
    empty_response  model returned nothing

Run:
    python agent.py                                # prompt v1, gpt-4o-mini
    python agent.py --prompt v2 --model openai/gpt-4o
Chat commands: /reset (clear history)  /save (download working copy)  /quit

Everything is logged to logs/session_<time>.jsonl (useful badge evidence).
"""

import argparse
import inspect
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from e2b_code_interpreter import Sandbox

from prompts import PROMPTS
from tools import WORKDIR, SandboxTools

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_CSV = Path("data") / "Student_Depression_Dataset.csv"
MAX_STEPS = 5
PLOTS_DIR = f"{WORKDIR}/plots"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}

# ---------------------------------------------------------------------- #
# Tool schemas: the only description of the tools the model ever sees
# ---------------------------------------------------------------------- #
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run Python code in a persistent Jupyter-style kernel inside a sandbox. "
                "Working directory is /home/user/data. pandas and matplotlib are available. "
                "Variables persist between calls. Use print() to show values. Returns "
                "STATUS, STDOUT, RESULT, STDERR and ERROR sections, cut to 4000 characters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute."}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file in /home/user/data, a page at a time, with line numbers "
                "(the numbers are not part of the file). Max 200 lines per call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /home/user/data, or absolute inside it."},
                    "start_line": {"type": "integer", "description": "First line to return (1-based). Default 1."},
                    "max_lines": {"type": "integer", "description": "Number of lines to return. Default 50, max 200."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create a text file in /home/user/data. Refuses to replace an existing file "
                "unless overwrite is true. The original/ folder is read-only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /home/user/data."},
                    "content": {"type": "string", "description": "Full file content."},
                    "overwrite": {"type": "boolean", "description": "Replace an existing file. Default false."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace one exact, unique occurrence of old_text with new_text in a file. "
                "Fails if old_text is missing or appears more than once. For changing CSV "
                "data, prefer pandas in run_python."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /home/user/data."},
                    "old_text": {"type": "string", "description": "Exact text to replace, without line numbers."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]


@dataclass
class AgentResult:
    answer: str = ""
    stop_reason: str = ""
    steps_used: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    plots: list = field(default_factory=list)


def _preview(text: str, limit: int = 400) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + f" ... [+{len(text) - limit} chars]"


class Agent:
    def __init__(self, tools: SandboxTools, system_prompt: str, model: str = DEFAULT_MODEL,
                 max_steps: int = MAX_STEPS, verbose: bool = True, log_dir: str = "logs",
                 log_path: str | None = None):
        self.key = os.environ["OPENROUTER_API_KEY"]
        self.tools = tools
        self.model = model
        self.max_steps = max_steps
        self.verbose = verbose
        self.messages = [{"role": "system", "content": system_prompt}]
        self.registry = {
            "run_python": tools.run_python,
            "read_file": tools.read_file,
            "write_file": tools.write_file,
            "edit_file": tools.edit_file,
        }
        self._seen_plots: set[str] = set()
        tools.run_python(f"import os\nos.makedirs('{PLOTS_DIR}', exist_ok=True)")

        Path(log_dir).mkdir(exist_ok=True)
        self.log_path = Path(log_path) if log_path else \
            Path(log_dir) / f"session_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        self._log({"event": "start", "model": model, "max_steps": max_steps,
                   "system_prompt": system_prompt})

    # ---------------- helpers ---------------- #
    def _say(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _log(self, event: dict) -> None:
        event["time"] = datetime.now().isoformat(timespec="seconds")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def reset(self) -> None:
        """Clear chat history (keeps the system prompt)."""
        self.messages = self.messages[:1]
        self._log({"event": "reset"})

    def _call_llm(self, tool_choice: str = "auto") -> dict:
        body = {"model": self.model, "messages": self.messages,
                "tools": TOOL_SCHEMAS, "tool_choice": tool_choice}
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "X-Title": "King data-analysis agent"}
        last_error = "unknown error"
        for attempt in range(3):
            try:
                r = requests.post(API_URL, headers=headers, json=body, timeout=90)
                data = r.json()
                if r.ok and data.get("choices"):
                    return data
                last_error = f"HTTP {r.status_code}: {_preview(data.get('error', data), 300)}"
                if r.status_code not in RETRY_STATUS:
                    break
            except (requests.RequestException, ValueError) as e:
                last_error = f"{type(e).__name__}: {e}"
            self._say(f"  [retry {attempt + 1}/2] {last_error}")
            time.sleep(2 ** attempt)
        raise RuntimeError(last_error)

    @staticmethod
    def _add_usage(result: AgentResult, data: dict) -> None:
        usage = data.get("usage") or {}
        result.prompt_tokens += usage.get("prompt_tokens", 0)
        result.completion_tokens += usage.get("completion_tokens", 0)

    def _execute(self, call: dict) -> str:
        """Run one tool call. Always returns a string for the model."""
        name = call.get("function", {}).get("name", "")
        func = self.registry.get(name)
        if func is None:
            return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(self.registry)}"
        try:
            args = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError as e:
            return f"ERROR: tool arguments were not valid JSON ({e})"
        allowed = set(inspect.signature(func).parameters) - {"timeout"}  # model can't set timeouts
        extra = set(args) - allowed
        if extra:
            return f"ERROR: unexpected argument(s) {sorted(extra)} for {name}. Allowed: {sorted(allowed)}"
        try:
            return func(**args)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"

    def _wrap_up(self, result: AgentResult) -> str:
        """Called when the step limit is hit: one final call with tools disabled."""
        self.messages.append({"role": "user", "content": (
            f"[NOTICE FROM THE APPLICATION] You have used all {self.max_steps} steps. "
            "Do not call any tools. Report what you found so far, give the answer if you "
            "have it, and state clearly what is unfinished.")})
        try:
            data = self._call_llm(tool_choice="none")
            self._add_usage(result, data)
            text = data["choices"][0]["message"].get("content") or "(no summary returned)"
        except RuntimeError as e:
            text = f"(wrap-up call failed: {e})"
        self.messages.append({"role": "assistant", "content": text})
        return f"WARNING: stopped at the {self.max_steps}-step limit before finishing.\n\n{text}"

    def _collect_plots(self) -> list[str]:
        """Download any new image saved in /home/user/data/plots to outputs/plots."""
        try:
            entries = self.tools.sandbox.files.list(PLOTS_DIR)
        except Exception:
            return []
        saved = []
        for entry in entries:
            if entry.name.lower().endswith((".png", ".jpg", ".jpeg", ".svg")) \
                    and entry.path not in self._seen_plots:
                self._seen_plots.add(entry.path)
                data = self.tools.sandbox.files.read(entry.path, format="bytes")
                out_dir = Path("outputs") / "plots"
                out_dir.mkdir(parents=True, exist_ok=True)
                target = out_dir / entry.name
                target.write_bytes(bytes(data))
                saved.append(str(target))
        return saved

    # ---------------- the loop ---------------- #
    def run(self, user_prompt: str) -> AgentResult:
        result = AgentResult()
        failed_calls: set[tuple[str, str]] = set()  # identical calls that already failed this turn
        start = time.perf_counter()
        self.messages.append({"role": "user", "content": user_prompt})
        self._log({"event": "user", "content": user_prompt})

        for step in range(1, self.max_steps + 1):
            result.steps_used = step
            try:
                data = self._call_llm()
            except RuntimeError as e:
                result.stop_reason = "api_error"
                result.answer = f"The model API failed: {e}"
                break
            self._add_usage(result, data)

            msg = data["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            assistant_msg = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                assistant_msg["tool_calls"] = calls
            self.messages.append(assistant_msg)
            self._log({"event": "assistant", "step": step, "content": msg.get("content"),
                       "tool_calls": calls})

            if msg.get("content") and calls:
                self._say(f"\n[step {step}/{self.max_steps}] model says: {_preview(msg['content'], 300)}")

            if not calls:  # no tool requested -> this is the final answer
                result.answer = msg.get("content") or ""
                result.stop_reason = "completed" if result.answer.strip() else "empty_response"
                break

            for call in calls:
                result.tool_calls += 1
                fn = call.get("function", {})
                self._say(f"\n[step {step}/{self.max_steps}] tool -> {fn.get('name')}")
                self._say("  args: " + _preview(fn.get("arguments", ""), 600).replace("\\n", "\n        "))
                key = (fn.get("name", ""), (fn.get("arguments") or "").strip())
                if key in failed_calls:
                    # Eval run 1 showed the model re-sending identical failing code,
                    # wasting steps. Refuse the repeat and push it to change approach.
                    output = ("ERROR: you already made this exact call in this turn and it failed. "
                              "It was not run again. Read the earlier error and change the code "
                              "or your approach.")
                else:
                    output = self._execute(call)
                    if output.startswith(("ERROR", "STATUS: error")):
                        failed_calls.add(key)
                self._say("  result: " + _preview(output, 600).replace("\n", "\n          "))
                self.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": output})
                self._log({"event": "tool", "step": step, "name": fn.get("name"),
                           "arguments": fn.get("arguments"), "output": output})
        else:
            # loop finished without a break -> limit reached
            result.stop_reason = "max_steps"
            result.answer = self._wrap_up(result)

        result.plots = self._collect_plots()
        result.seconds = round(time.perf_counter() - start, 1)
        self._log({"event": "result", **asdict(result)})
        self._say(f"\n[stop] reason={result.stop_reason} | steps={result.steps_used}/{self.max_steps} "
                  f"| tool_calls={result.tool_calls} | tokens in/out="
                  f"{result.prompt_tokens}/{result.completion_tokens} | {result.seconds}s")
        return result


# ---------------------------------------------------------------------- #
# Terminal chat
# ---------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="v1", choices=list(PROMPTS))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    args = parser.parse_args()

    load_dotenv()
    for var in ("OPENROUTER_API_KEY", "E2B_API_KEY"):
        if not os.getenv(var):
            sys.exit(f"{var} missing from .env")
    if PROMPTS[args.prompt] is None:
        sys.exit(f"Prompt {args.prompt} has not been written yet in prompts.py")
    csv_path = Path(args.csv)
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path.resolve()}")

    sandbox = Sandbox.create(timeout=900)
    try:
        tools = SandboxTools(sandbox)
        tools.upload_csv(str(csv_path))
        agent = Agent(tools, PROMPTS[args.prompt], model=args.model)
        print(f"Agent ready | model={args.model} | prompt={args.prompt} | log={agent.log_path}")
        print("Commands: /reset  /save  /quit")

        while True:
            question = input("\nyou> ").strip()
            if not question:
                continue
            if question in ("/quit", "/exit"):
                break
            if question == "/reset":
                agent.reset()
                print("History cleared.")
                continue
            if question == "/save":
                print("Saved working copy to", tools.download_file(csv_path.name))
                continue
            sandbox.set_timeout(900)  # keep the sandbox alive while you chat
            res = agent.run(question)
            print(f"\nagent> {res.answer}")
            if res.plots:
                print("plots saved:", ", ".join(res.plots))
    except KeyboardInterrupt:
        pass
    finally:
        sandbox.kill()
        print("\nSandbox killed.")


if __name__ == "__main__":
    main()
