"""Launch a controller project with the shared train and play entry points."""

import argparse
import importlib
from pathlib import Path
import runpy
import sys


def launch(entry_file: str, mode: str, package: str) -> None:
    project_root = Path(entry_file).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    # The project package registers string entry points. Isaac Sim imports
    # still occur after AppLauncher starts in the shared script.
    task = importlib.import_module(package).TASK_ID
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task", default=task)
    selected, forwarded = parser.parse_known_args(sys.argv[1:])
    if selected.task != task:
        parser.error(f"This project uses --task {task}.")

    script = Path(__file__).with_name(f"{mode}.py")
    original_argv = sys.argv
    try:
        sys.argv = [str(script), "--task", task, *forwarded]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = original_argv
