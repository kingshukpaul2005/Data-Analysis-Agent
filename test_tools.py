"""
test_tools.py - checks every tool by hand, with no LLM involved (Stage 3)

Run from the folder that contains tools.py:
    python test_tools.py                                     # default dataset path
    python test_tools.py data\\Student_Depression_Dataset.csv

Each check prints PASS/FAIL plus the exact string the LLM would receive.
"""

import hashlib
import sys
from pathlib import Path

from dotenv import load_dotenv
from e2b_code_interpreter import Sandbox

from tools import SandboxTools

DEFAULT_CSV = Path("data") / "Student_Depression_Dataset.csv"
results = []


def check(name: str, output: str, expect: str | None = None, expect_not: str | None = None):
    ok = (expect is None or expect in output) and (expect_not is None or expect_not not in output)
    results.append((name, ok))
    print(f"\n--- {name}: {'PASS' if ok else 'FAIL'}")
    print(output[:700] + ("\n[...]" if len(output) > 700 else ""))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    load_dotenv()
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path.resolve()}")
    original_hash = sha256(csv_path)
    name = csv_path.name

    sandbox = Sandbox.create(timeout=300)
    try:
        tools = SandboxTools(sandbox)
        working = tools.upload_csv(str(csv_path))
        print(f"Uploaded working copy to {working}")

        # ---------- run_python ----------
        check("run_python: load dataset",
              tools.run_python(
                  "import pandas as pd\n"
                  f"df = pd.read_csv('{name}')\n"   # relative path -> workspace
                  "print(df.shape)\nprint(list(df.columns))"),
              expect="STATUS: ok")
        check("run_python: variables persist between calls",
              tools.run_python("print(len(df))"), expect="STATUS: ok")
        check("run_python: error is reported, not raised",
              tools.run_python("print(undefined_variable)"), expect="NameError")
        check("run_python: huge output is truncated",
              tools.run_python("print('x' * 20000)"), expect="characters truncated")
        check("run_python: timeout is reported",
              tools.run_python("import time\ntime.sleep(15)", timeout=3), expect="STATUS: error")
        check("run_python: kernel still usable after timeout",
              tools.run_python("print(6 * 7)"), expect="42")

        # ---------- read_file ----------
        check("read_file: first 5 lines",
              tools.read_file(name, start_line=1, max_lines=5), expect="lines 1-5 of")
        check("read_file: paging further down",
              tools.read_file(name, start_line=100, max_lines=3), expect="lines 100-102 of")
        check("read_file: past end of file",
              tools.read_file(name, start_line=10_000_000), expect="past the end")
        check("read_file: missing file",
              tools.read_file("no_such_file.csv"), expect="ERROR")
        check("read_file: absolute path outside workspace blocked",
              tools.read_file("/etc/passwd"), expect="access denied")
        check("read_file: ../ escape blocked",
              tools.read_file("../../../etc/passwd"), expect="access denied")

        # ---------- write_file ----------
        check("write_file: create new file",
              tools.write_file("notes.md", "# Notes\nstatus: draft\nowner: agent\n"), expect="OK")
        check("write_file: refuses to overwrite by default",
              tools.write_file("notes.md", "replaced"), expect="already exists")
        check("write_file: overwrite when asked",
              tools.write_file("notes.md", "# Notes\nstatus: draft\nstatus: draft\n", overwrite=True),
              expect="OK")
        check("write_file: backup folder is read-only",
              tools.write_file(f"original/{name}", "tampered", overwrite=True), expect="access denied")

        # ---------- edit_file ----------
        check("edit_file: ambiguous match rejected",
              tools.edit_file("notes.md", "status: draft", "status: final"), expect="appears 2 times")
        check("edit_file: unique match replaced",
              tools.edit_file("notes.md", "# Notes\nstatus: draft", "# Notes\nstatus: final"),
              expect="OK")
        check("edit_file: change is really in the file",
              tools.read_file("notes.md"), expect="status: final")
        check("edit_file: text not found",
              tools.edit_file("notes.md", "does not exist", "x"), expect="not found")
        check("edit_file: backup folder is read-only",
              tools.edit_file(f"original/{name}", "a", "b"), expect="access denied")

        # ---------- working copy edit + download ----------
        check("run_python: edit working copy with pandas",
              tools.run_python(
                  f"df = pd.read_csv('{name}')\n"
                  "df['row_checked'] = True\n"
                  f"df.to_csv('{name}', index=False)\n"
                  "print('saved', df.shape)"),
              expect="STATUS: ok")
        check("backup still unchanged inside sandbox",
              tools.run_python(f"print('row_checked' in pd.read_csv('original/{name}').columns)"),
              expect="False")
        saved = tools.download_file(name)
        check("download: edited copy saved locally",
              f"saved to {saved}\n" + saved.read_text(encoding="utf-8").splitlines()[0],
              expect="row_checked")
        check("local original file untouched",
              "same hash" if sha256(csv_path) == original_hash else "HASH CHANGED",
              expect="same hash")

    finally:
        sandbox.kill()
        print("\nSandbox killed.")

    passed = sum(ok for _, ok in results)
    print(f"\n=== {passed}/{len(results)} checks passed ===")
    for name_, ok in results:
        if not ok:
            print(f"  FAIL: {name_}")


if __name__ == "__main__":
    main()
