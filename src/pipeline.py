# src/pipeline.py

import os
import subprocess
import sys


def run_script(script_name):
    print(f"\n==============================")
    print(f"Running {script_name}")
    print(f"==============================\n")

    result = subprocess.run(
        [sys.executable, f"src/{script_name}"],
        check=True
    )

    if result.returncode != 0:
        raise RuntimeError(f"{script_name} failed")


def main():
    run_script("preprocess.py")
    run_script("train.py")
    run_script("evaluate.py")

    print("\n🎉 FULL PIPELINE COMPLETED SUCCESSFULLY\n")


if __name__ == "__main__":
    main()