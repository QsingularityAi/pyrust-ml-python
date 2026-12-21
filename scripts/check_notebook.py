"""Run the tutorial in the active Python environment without modifying it."""

from pathlib import Path
import sys
import os

import nbformat
from nbclient import NotebookClient

os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
source = Path(__file__).resolve().parents[1] / "examples/tabular.ipynb"
book = nbformat.read(source, as_version=4)
NotebookClient(book, timeout=120, kernel_name="python3").execute()
for cell in book.cells:
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            print(out.text.strip())
