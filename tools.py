"""
tools.py - sandbox tools for the data-analysis agent (Stage 3)

Four tools the LLM will be allowed to call. Every one of them:
  * acts only inside the E2B sandbox, never on your machine
  * is restricted to /home/user/data (the "workspace")
  * returns a plain string and never raises, so the agent loop can feed any
    failure back to the model as text and let it correct itself

Layout inside the sandbox:
    /home/user/data/<name>.csv            working copy the agent may change
    /home/user/data/original/<name>.csv   untouched backup, write tools refuse it

Two helpers are for your app only and are NOT exposed to the model:
    upload_csv()     copy a local CSV into the sandbox
    download_file()  save a sandbox file into ./outputs (never over your original)
"""

import posixpath
from datetime import datetime
from pathlib import Path

from e2b_code_interpreter import Sandbox

WORKDIR = "/home/user/data"
BACKUP_DIR = f"{WORKDIR}/original"
MAX_OUTPUT_CHARS = 4000    # keeps tool results (and token costs) small
MAX_READ_LINES = 200       # read_file never returns more than this per call


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the start and the end (errors usually appear at the end)."""
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - limit
    return f"{text[:half]}\n\n... [{cut} characters truncated] ...\n\n{text[-half:]}"


class SandboxTools:
    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox
        # Create the workspace and make it the default folder for relative paths
        self.sandbox.run_code(
            "import os\n"
            f"os.makedirs('{BACKUP_DIR}', exist_ok=True)\n"
            f"os.chdir('{WORKDIR}')"
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _resolve(self, path: str, writing: bool = False) -> str:
        """Turn any path into an absolute workspace path, or refuse it."""
        if not path or not path.strip():
            raise ValueError("path is empty")
        path = path.strip().replace("\\", "/")
        full = path if path.startswith("/") else posixpath.join(WORKDIR, path)
        full = posixpath.normpath(full)  # collapses ../ tricks
        if full != WORKDIR and not full.startswith(WORKDIR + "/"):
            raise ValueError(f"access denied: '{path}' is outside {WORKDIR}")
        if writing and (full == BACKUP_DIR or full.startswith(BACKUP_DIR + "/")):
            raise ValueError("access denied: the original/ backup folder is read-only")
        return full

    def _exists(self, full: str) -> bool:
        try:
            self.sandbox.files.read(full)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    # App-only helpers (not tools)
    # ------------------------------------------------------------------ #
    def upload_csv(self, local_path: str) -> str:
        """Upload a backup and a working copy. Returns the working copy path."""
        local = Path(local_path)
        data = local.read_bytes()
        self.sandbox.files.write(f"{BACKUP_DIR}/{local.name}", data)
        self.sandbox.files.write(f"{WORKDIR}/{local.name}", data)
        return f"{WORKDIR}/{local.name}"

    def download_file(self, sandbox_path: str, local_dir: str = "outputs") -> Path:
        """Save a sandbox file locally as a new, timestamped file."""
        full = self._resolve(sandbox_path)
        data = self.sandbox.files.read(full, format="bytes")
        out_dir = Path(local_dir)
        out_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = out_dir / f"edited_{stamp}_{posixpath.basename(full)}"
        target.write_bytes(bytes(data))
        return target

    # ------------------------------------------------------------------ #
    # Tools the LLM can call
    # ------------------------------------------------------------------ #
    def run_python(self, code: str, timeout: int = 60) -> str:
        """Run Python in the sandbox's persistent kernel (variables persist)."""
        try:
            ex = self.sandbox.run_code(code, timeout=timeout)
        except Exception as e:
            return f"STATUS: error\nERROR: execution failed ({type(e).__name__}): {e}"

        stdout = "".join(ex.logs.stdout or [])
        stderr = "".join(ex.logs.stderr or [])
        parts = [f"STATUS: {'error' if ex.error else 'ok'}"]
        if stdout:
            parts.append(f"STDOUT:\n{stdout.rstrip()}")
        if ex.text:
            parts.append(f"RESULT:\n{ex.text}")
        if stderr:
            parts.append(f"STDERR:\n{stderr.rstrip()}")
        if ex.error:
            parts.append(f"ERROR: {ex.error.name}: {ex.error.value}\n{ex.error.traceback}")
        if len(parts) == 1:
            parts.append("(code ran with no output - use print() to see values)")
        return _truncate("\n\n".join(parts))

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 50) -> str:
        """Return numbered lines from a file, a page at a time."""
        try:
            full = self._resolve(path)
            text = self.sandbox.files.read(full)
        except Exception as e:
            return f"ERROR: {e}"

        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        count = max(1, min(int(max_lines), MAX_READ_LINES))
        chunk = lines[start - 1:start - 1 + count]
        if not chunk:
            return f"ERROR: start_line {start} is past the end of the file ({total} lines)"
        end = start + len(chunk) - 1
        body = "\n".join(f"{n:>5} | {line}" for n, line in enumerate(chunk, start))
        header = f"{full} - lines {start}-{end} of {total} (line numbers are not part of the file)"
        return _truncate(f"{header}\n{body}")

    def write_file(self, path: str, content: str, overwrite: bool = False) -> str:
        """Create a file. Refuses to replace an existing one unless overwrite=True."""
        try:
            full = self._resolve(path, writing=True)
            if not overwrite and self._exists(full):
                return (f"ERROR: {full} already exists. Use edit_file to change it, "
                        "or call write_file again with overwrite=true.")
            self.sandbox.files.write(full, content)
        except Exception as e:
            return f"ERROR: {e}"
        n_lines = content.count("\n") + (0 if content.endswith("\n") else 1)
        return f"OK: wrote {len(content)} characters ({n_lines} lines) to {full}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        """Replace one exact, unique occurrence of old_text with new_text."""
        if not old_text:
            return "ERROR: old_text is empty"
        try:
            full = self._resolve(path, writing=True)
            text = self.sandbox.files.read(full)
        except Exception as e:
            return f"ERROR: {e}"

        # Windows-style files (common for Kaggle CSVs) use \r\n line endings
        if "\r\n" in text and "\r\n" not in old_text:
            old_text = old_text.replace("\n", "\r\n")
            new_text = new_text.replace("\n", "\r\n")

        count = text.count(old_text)
        if count == 0:
            return (f"ERROR: old_text not found in {full}. Read the file first and copy "
                    "the text exactly, without the line-number prefix.")
        if count > 1:
            return (f"ERROR: old_text appears {count} times in {full}. "
                    "Include more surrounding text so it matches exactly once.")

        line_no = text[:text.index(old_text)].count("\n") + 1
        try:
            self.sandbox.files.write(full, text.replace(old_text, new_text, 1))
        except Exception as e:
            return f"ERROR: {e}"
        return f"OK: replaced 1 occurrence starting at line {line_no} of {full}"
