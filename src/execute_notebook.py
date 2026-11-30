#!/usr/bin/env python3
"""Actually execute a notebook in a fresh, socket-free IPython process.

Usage:
    python src/execute_notebook.py /absolute/path/notebook.ipynb --cwd /project

This is an execution adapter, not an output synthesizer.  Every code cell runs
through InteractiveShell.run_cell(store_history=True).  Execution counts come
from its ExecutionResult.  Python streams, explicit rich displays, last-value
results and errors are captured in their actual order.  The notebook is saved
after every cell, and the first error stops execution with a nonzero exit code.

No Jupyter kernel, ZMQ channel, TCP listener or IPC socket is created.  This
headless adapter does not provide frontend widget comms or interactive input.
Plots may be displayed with IPython.display.Image or a MIME representation.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import IPython
from IPython.core.displayhook import DisplayHook
from IPython.core.displaypub import DisplayPublisher
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat
from traitlets.config import Config


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_safe(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if hasattr(value, "item"):
        return json_safe(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def mime_safe(data):
    result = {}
    for mime, value in (data or {}).items():
        if isinstance(value, bytes) and mime in {"image/png", "image/jpeg", "image/gif", "application/pdf"}:
            result[mime] = base64.b64encode(value).decode("ascii")
        else:
            result[mime] = json_safe(value)
    return result


class OutputCollector:
    def __init__(self, outputs, display_references):
        self.outputs = outputs
        self.display_references = display_references
        self.clear_on_next_output = False

    def _prepare(self):
        if self.clear_on_next_output:
            self.clear(wait=False)

    def stream(self, name, text):
        if not text:
            return
        self._prepare()
        if self.outputs and self.outputs[-1].output_type == "stream" and self.outputs[-1].name == name:
            self.outputs[-1].text += text
        else:
            self.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))

    def rich(self, data, metadata=None, transient=None, update=False, execute_result=False):
        self._prepare()
        data, metadata = mime_safe(data), json_safe(metadata or {})
        display_id = (transient or {}).get("display_id")
        if update:
            # update_display_data is a live protocol message, not a persisted
            # nbformat output type. Apply it to its real previously displayed objects.
            for prior in self.display_references.get(display_id, []):
                prior.data, prior.metadata = data.copy(), metadata.copy()
            return
        if execute_result:
            output = nbformat.v4.new_output("execute_result", data=data, metadata=metadata, execution_count=None)
        else:
            output = nbformat.v4.new_output("display_data", data=data, metadata=metadata)
        self.outputs.append(output)
        if display_id is not None:
            self.display_references.setdefault(display_id, []).append(output)

    def error(self, error_type, error_value, formatted_traceback):
        self._prepare()
        self.outputs.append(nbformat.v4.new_output(
            "error", ename=error_type.__name__, evalue=str(error_value),
            traceback=[str(line) for line in formatted_traceback],
        ))

    def clear(self, wait=False):
        if wait:
            self.clear_on_next_output = True
            return
        old_ids = {id(o) for o in self.outputs}
        for display_id, refs in list(self.display_references.items()):
            retained = [r for r in refs if id(r) not in old_ids]
            if retained:
                self.display_references[display_id] = retained
            else:
                self.display_references.pop(display_id, None)
        self.outputs.clear()
        self.clear_on_next_output = False


class OrderedStream(io.TextIOBase):
    def __init__(self, collector, name):
        self.collector, self.name = collector, name

    @property
    def encoding(self):
        return "utf-8"

    def writable(self):
        return True

    def isatty(self):
        return False

    def write(self, text):
        if not isinstance(text, str):
            raise TypeError("Text stream expects str")
        self.collector.stream(self.name, text)
        return len(text)

    def flush(self):
        return None


class NotebookDisplayHook(DisplayHook):
    """Retain IPython's real result/history handling, but capture its MIME bundle."""
    collector = None

    def write_output_prompt(self):
        return None

    def write_format_data(self, format_dict, md_dict=None):
        if self.collector is not None:
            self.collector.rich(format_dict, md_dict, execute_result=True)

    def finish_displayhook(self):
        self._is_active = False


class NotebookPublisher(DisplayPublisher):
    collector = None

    def publish(self, data, metadata=None, source=None, *, transient=None, update=False, **kwargs):
        self.collector.rich(data, metadata, transient, update)

    def clear_output(self, wait=False):
        self.collector.clear(wait=wait)


class SocketFreeShell(InteractiveShell):
    collector = None

    def _showtraceback(self, etype, evalue, stb):
        if self.collector is None:
            return super()._showtraceback(etype, evalue, stb)
        self.collector.error(etype, evalue, stb)


def save_notebook(nb, path):
    # Validation includes the MIME bundles and error/output schemas.  Atomic
    # replacement keeps the last completed cell available if a later cell fails.
    nbformat.validate(nb)
    json.dumps(json_safe(nb), allow_nan=False)
    temporary = path.with_name(path.name + ".executing.tmp")
    nbformat.write(nb, temporary)
    temporary.replace(path)


def execute_notebook(path, cwd):
    path, cwd = Path(path).resolve(), Path(cwd).resolve()
    if not path.is_file() or not cwd.is_dir():
        raise FileNotFoundError("Notebook file and working directory must exist")
    os.chdir(cwd)
    if str(cwd) not in sys.path:
        sys.path.insert(0, str(cwd))
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    config = Config()
    config.HistoryManager.hist_file = ":memory:"
    config.HistoryManager.enabled = False
    config.InteractiveShell.colors = "nocolor"
    config.InteractiveShell.confirm_exit = False
    config.InteractiveShell.ast_node_interactivity = "last_expr"
    shell = SocketFreeShell.instance(config=config, displayhook_class=NotebookDisplayHook)
    shell.user_ns["__name__"] = "__main__"
    shell.user_ns["__file__"] = str(path)
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
            cell.metadata.pop("socket_free_execution", None)
    began, start_clock = utc_now(), time.monotonic()
    record = {
        "engine": "socket_free_ipython", "fresh_process": True,
        "python": platform.python_version(), "ipython": IPython.__version__,
        "started_utc": began, "working_directory": str(cwd),
        "notebook": str(path), "status": "running", "executed_code_cells": 0,
        "sockets_used": False, "code_cells": sum(c.cell_type == "code" for c in nb.cells),
    }
    nb.metadata["socket_free_execution"] = record
    save_notebook(nb, path)
    display_references = {}
    failed = False
    for position, cell in enumerate(nb.cells, start=1):
        if cell.cell_type != "code":
            continue
        print(f"Executing {path.name} physical cell {position}", flush=True)
        collector = OutputCollector(cell.outputs, display_references)
        shell.collector = shell.displayhook.collector = collector
        cell_began, cell_clock = utc_now(), time.monotonic()
        result, caught = None, None
        original_stdin = sys.stdin
        try:
            with capture_output(stdout=True, stderr=True, display=True):
                # capture_output restores original process streams/publisher;
                # ordered wrappers retain interleaved stream/display ordering.
                sys.stdout = OrderedStream(collector, "stdout")
                sys.stderr = OrderedStream(collector, "stderr")
                sys.stdin = io.StringIO("")
                publisher = NotebookPublisher(parent=shell)
                publisher.collector = collector
                shell.display_pub = publisher
                result = shell.run_cell(cell.source, store_history=True, silent=False,
                                        cell_id=cell.get("id"))
        except BaseException as exc:
            caught = exc
        finally:
            sys.stdin = original_stdin
            shell.collector = shell.displayhook.collector = None
        error = caught
        if result is not None:
            cell.execution_count = result.execution_count
            error = error or result.error_before_exec or result.error_in_exec
        for output in cell.outputs:
            if output.output_type == "execute_result":
                output.execution_count = cell.execution_count
        if error is not None and not any(o.output_type == "error" for o in cell.outputs):
            collector.error(type(error), error, traceback.format_exception(type(error), error, error.__traceback__))
        status = "failed" if error is not None else ("passed" if cell.execution_count is not None else "empty_no_execution")
        cell.metadata["socket_free_execution"] = {
            "started_utc": cell_began, "finished_utc": utc_now(),
            "duration_seconds": round(time.monotonic() - cell_clock, 6),
            "status": status, "execution_count": cell.execution_count,
        }
        record["executed_code_cells"] = sum(c.cell_type == "code" and c.execution_count is not None for c in nb.cells)
        record["last_physical_cell"] = position
        if error is not None:
            record.update({"status": "failed", "failed_physical_cell": position,
                           "error_type": type(error).__name__, "error": str(error)})
            failed = True
        nb.metadata["socket_free_execution"] = record
        save_notebook(nb, path)
        if failed:
            print(f"FAILED {path.name} cell {position}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            break
    record.update({"status": "failed" if failed else "passed", "finished_utc": utc_now(),
                   "duration_seconds": round(time.monotonic() - start_clock, 6)})
    nb.metadata["socket_free_execution"] = record
    save_notebook(nb, path)
    print(json.dumps(json_safe(record), allow_nan=False), flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--cwd", required=True, type=Path)
    args = parser.parse_args()
    return execute_notebook(args.notebook, args.cwd)


if __name__ == "__main__":
    raise SystemExit(main())
