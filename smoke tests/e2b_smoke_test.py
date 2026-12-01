"""
E2B smoke test
--------------
Checks the sandbox side of your agent before you connect it to the LLM:
  1. Your E2B key works and a sandbox starts (and how long that takes).
  2. A COPY of your CSV can be uploaded; the original is never touched.
  3. pandas code runs inside the sandbox and returns stdout / errors.
  4. The sandbox can edit the copy, and you can download the edited version.
  5. A deliberate error is reported back cleanly (your agent needs this to self-correct).

Setup:
    pip install e2b-code-interpreter python-dotenv
    Add a second line to your existing .env:
        E2B_API_KEY=e2b_...

Run:
    python e2b_smoke_test.py                 # uses a small generated sample CSV
    python e2b_smoke_test.py data/sales.csv  # uses a copy of your own CSV
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from e2b_code_interpreter import Sandbox

SANDBOX_CSV = "/home/user/data/working_copy.csv"

SAMPLE_CSV = (
    "month,region,revenue\n"
    "2026-01,North,120\n"
    "2026-02,North,180\n"
    "2026-01,South,95\n"
    "2026-02,South,160\n"
)


def show(execution) -> bool:
    """Print what the agent would receive; return True if the code succeeded."""
    stdout = "".join(execution.logs.stdout or []).strip()
    stderr = "".join(execution.logs.stderr or []).strip()
    if stdout:
        print("  stdout:\n   ", stdout.replace("\n", "\n    "))
    if stderr:
        print("  stderr:", stderr)
    if execution.error:
        print(f"  error: {execution.error.name}: {execution.error.value}")
        return False
    return True


def main() -> None:
    load_dotenv()  # the E2B SDK does not read .env by itself
    if not os.getenv("E2B_API_KEY"):
        sys.exit("E2B_API_KEY not found in .env")

    # Read the original locally; only a copy goes into the sandbox.
    if len(sys.argv) > 1:
        original = Path(sys.argv[1])
        csv_text = original.read_text(encoding="utf-8")
        print(f"Using a copy of {original} ({len(csv_text)} chars). Original stays untouched.")
    else:
        csv_text = SAMPLE_CSV
        print("Using generated sample CSV.")

    results = {}
    start = time.perf_counter()
    sandbox = Sandbox.create(timeout=300)  # sandbox auto-shuts after 5 min idle
    print(f"\n[1] Sandbox started in {time.perf_counter() - start:.1f}s (id {sandbox.sandbox_id})")
    results["start"] = True

    try:
        print("\n[2] Upload working copy")
        sandbox.files.write(SANDBOX_CSV, csv_text)
        results["upload"] = sandbox.files.read(SANDBOX_CSV) == csv_text
        print("  round-trip matches:", results["upload"])

        print("\n[3] Run pandas analysis")
        results["analysis"] = show(sandbox.run_code(
            "import pandas as pd\n"
            f"df = pd.read_csv('{SANDBOX_CSV}')\n"
            "print(df.shape)\n"
            "print(df.head())\n"
            "print(df.describe(include='all').T.head(10))",
            timeout=30,
        ))

        print("\n[4] Edit the copy and download it")
        results["edit"] = show(sandbox.run_code(
            "import pandas as pd\n"
            f"df = pd.read_csv('{SANDBOX_CSV}')\n"
            "df['smoke_test_flag'] = True\n"
            f"df.to_csv('{SANDBOX_CSV}', index=False)\n"
            "print('rows written:', len(df))",
            timeout=30,
        ))
        edited = sandbox.files.read(SANDBOX_CSV)
        Path("smoke_test_edited.csv").write_text(edited, encoding="utf-8")
        results["edit"] = results["edit"] and "smoke_test_flag" in edited.splitlines()[0]
        print("  downloaded to smoke_test_edited.csv, new column present:", results["edit"])

        print("\n[5] Deliberate error (should be reported, not crash)")
        failed_cleanly = not show(sandbox.run_code("import pandas as pd\npd.read_csv('/no/such/file.csv')"))
        results["error_reporting"] = failed_cleanly

    finally:
        sandbox.kill()
        print("\nSandbox killed.")

    print("\n=== Summary ===")
    for name, ok in results.items():
        print(f"  {name:<16} {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
