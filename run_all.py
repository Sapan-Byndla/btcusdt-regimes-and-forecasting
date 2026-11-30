"""Run the numbered notebooks in separate Python processes and save their outputs."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


def main():
    project = Path(__file__).resolve().parent
    environment = os.environ.copy()
    environment["BTC_PROJECT_DIR"] = str(project)
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"]:
        environment[variable] = "1"
    outputs = project / "work" / "executed"
    outputs.mkdir(parents=True, exist_ok=True)
    for original in sorted((project / "notebooks").glob("*.ipynb")):
        executed = outputs / original.name
        shutil.copyfile(original, executed)
        print("Running", original.name, flush=True)
        subprocess.run(
            [sys.executable, str(project / "src" / "execute_notebook.py"), str(executed), "--cwd", str(project)],
            env=environment, check=True,
        )
    print("Executed notebooks:", outputs)
    print("Tables and figures:", project / "work" / "results")


if __name__ == "__main__":
    main()
