#!/usr/bin/env python3
"""
Script to run the entire bat–rat analysis pipeline end‑to‑end.

This module calls each of the individual processing steps in sequence:

    1. Data processing (cleaning raw datasets)
    2. Feature engineering
    3. Exploratory data analysis (EDA) and figure generation
    4. Statistical modelling and table generation

The working directory should be the root of the repository (bat-rat-project).

Logs from each step are appended to `logs/run_log.txt`.  If an error
occurs in any step, it is printed to the console and the script aborts.

Usage:
    python run_all.py

This file is intentionally simple to keep the orchestration logic clear.
"""

import subprocess
import sys
from pathlib import Path


def run_step(script_name: str) -> None:
    """Run a Python script located in src/ and append output to the log.

    Parameters
    ----------
    script_name : str
        The filename of the script to run (e.g. "01_process_data.py").

    Raises
    ------
    subprocess.CalledProcessError
        If the script exits with a non‑zero status.
    """
    repo_root = Path(__file__).parent
    script_path = repo_root / "src" / script_name
    log_path = repo_root / "logs" / "run_log.txt"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n=== Running {script_name} ===\n")
        log_file.flush()
        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            log_file.write(result.stdout)
            if result.stderr:
                log_file.write("\n[stderr]\n" + result.stderr)
        except subprocess.CalledProcessError as exc:
            # Write any partial output before raising
            if exc.stdout:
                log_file.write(exc.stdout)
            if exc.stderr:
                log_file.write("\n[stderr]\n" + exc.stderr)
            log_file.write(f"\nScript {script_name} failed with exit code {exc.returncode}.\n")
            raise


def main() -> None:
    """Run all pipeline steps in sequence and abort on failure."""
    steps = [
        "01_process_data.py",
        "02_feature_engineering.py",
        "03_eda.py",
        "04_stats_models.py",
    ]
    for step in steps:
        try:
            run_step(step)
        except subprocess.CalledProcessError:
            print(f"Error encountered while running {step}. See logs/run_log.txt for details.")
            sys.exit(1)
    print("Pipeline executed successfully. See the 'reports' directory for outputs.")


if __name__ == "__main__":
    main()