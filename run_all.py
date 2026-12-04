"""Run the three split Quarto analysis notebooks sequentially in fresh Python processes."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NOTEBOOKS = [
    "01_Import_and_EDA.qmd",
    "02_Model_Training_and_Tuning.qmd",
    "03_XAI_Analysis.qmd",
]

CHUNK_PATTERN = re.compile(r"```\{python\}\r?\n(.*?)\r?\n```", re.DOTALL)


def extract_python_chunks(qmd_path: Path) -> str:
    """Extract and join all Python code chunks from a Quarto .qmd file."""
    text = qmd_path.read_text(encoding="utf-8")
    chunks = CHUNK_PATTERN.findall(text)
    return "\n\n".join(chunks) + "\n"


def run_notebook(qmd_path: Path, show_plots: bool) -> None:
    """Execute one notebook's Python chunks in an isolated subprocess."""
    code = extract_python_chunks(qmd_path)
    env = os.environ.copy()
    if not show_plots:
        env["MPLBACKEND"] = "Agg"

    print(f"\n=== Running {qmd_path.name} ===", flush=True)
    t0 = time.perf_counter()

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        prefix=f"{qmd_path.stem}_",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)

    try:
        subprocess.run([sys.executable, str(tmp_path)], env=env, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    print(f"=== Finished {qmd_path.name} in {elapsed:.1f}s ===", flush=True)


def main() -> None:
    """Parse CLI arguments and run the selected notebooks in order."""
    parser = argparse.ArgumentParser(
        description="Execute split wine quality analysis notebooks sequentially."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive matplotlib windows instead of running headless (Agg).",
    )
    parser.add_argument(
        "--only",
        choices=["1", "2", "3"],
        help="Run only notebook 1 (EDA), 2 (Model), or 3 (XAI).",
    )
    args = parser.parse_args()

    selected = [NOTEBOOKS[int(args.only) - 1]] if args.only else NOTEBOOKS
    total_t0 = time.perf_counter()

    for nb_name in selected:
        nb_path = Path(nb_name)
        if not nb_path.exists():
            raise FileNotFoundError(f"Notebook not found: {nb_path}")
        run_notebook(nb_path, show_plots=args.show)

    print(f"\nAll selected notebooks completed in {time.perf_counter() - total_t0:.1f}s.")


if __name__ == "__main__":
    main()
