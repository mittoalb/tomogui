"""Background jobs of the tomograd mode: nothing here blocks the Qt main thread.

* :func:`session_cmd` / :func:`stop_process`: start a command in its own process
  group (session) and stop the whole group without waiting (SIGTERM, then SIGKILL
  after a grace period from a QTimer), like a timeout harness. ``tomogui-tomograd``
  full execs ``tomograd recon``, which can start its own workers: killing only the
  direct child left them running on the GPU.
* :class:`ToolJob`: one tomograd agent-tool call (find_center, preview_slice,
  center_sweep, estimate_resources, find_mosaic_offsets, Auto COR) in a separate
  Python process (``python -m tomogui.tomograd_call``). The GUI process never
  touches the GPU, never holds the GIL for numpy/torch/h5py work, and the call can
  be cancelled; its GPU memory is returned when the process exits.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional

from PyQt5.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, pyqtSignal

# setsid + exec: the command keeps the PID QProcess knows and becomes its own process-group leader
_TRAMPOLINE = ("import os, sys\n"
               "try:\n    os.setsid()\nexcept OSError:\n    pass\n"
               "os.execvp(sys.argv[1], sys.argv[1:])\n")

GRACE_MS = 3000


def session_cmd(cmd: List[str]) -> List[str]:
    """``cmd`` wrapped so that it runs in a new session (POSIX); unchanged on Windows."""
    if os.name != "posix":
        return list(cmd)
    return [sys.executable, "-c", _TRAMPOLINE] + [str(c) for c in cmd]


def _signal_group(pid: int, sig) -> bool:
    """Send ``sig`` to the process group led by ``pid`` (only when it is its own group:
    never to TomoGUI's group), else to ``pid``. True when something was signalled."""
    if not pid or pid <= 0:
        return False
    if os.name != "posix":
        return False
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        pgid = pid                              # leader gone: its group may still have members
    except OSError:
        return False
    try:
        if pgid == pid and pgid != os.getpgid(0):
            os.killpg(pgid, sig)
        else:
            os.kill(pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def stop_process(p: QProcess, grace_ms: int = GRACE_MS) -> None:
    """Stop ``p`` and its process group without blocking: SIGTERM now, SIGKILL after ``grace_ms``."""
    try:
        if p.state() == QProcess.NotRunning:
            return
        pid = int(p.processId())
    except RuntimeError:                       # deleted C++ object
        return
    if os.name == "posix":
        _signal_group(pid, signal.SIGTERM)
    else:
        p.terminate()

    def _kill():
        if os.name == "posix":
            _signal_group(pid, signal.SIGKILL)          # also members that outlived the leader
        try:
            if p.state() != QProcess.NotRunning:
                p.kill()
        except RuntimeError:
            pass
    QTimer.singleShot(int(grace_ms), _kill)


def stop_process_blocking(p: QProcess, grace_ms: int = 2000) -> None:
    """Stop ``p`` and its group and wait for it (used only when the window closes)."""
    try:
        if p.state() == QProcess.NotRunning:
            return
        pid = int(p.processId())
    except RuntimeError:
        return
    if os.name == "posix":
        _signal_group(pid, signal.SIGTERM)
    else:
        p.terminate()
    if not p.waitForFinished(grace_ms):
        if os.name == "posix":
            _signal_group(pid, signal.SIGKILL)
        p.kill()
        p.waitForFinished(1000)


def _error(code: str, message: str, hint: str = "", **details) -> Dict[str, Any]:
    e = {"code": code, "message": message, "hint": hint}
    if details:
        e["details"] = details
    return {"ok": False, "error": e}


class ToolJob(QObject):
    """One ``tomogui.tomograd_call`` request in a child process.

    ``done(result)`` is emitted exactly once: the tool's result dict, or
    ``{"ok": False, "error": {"code": "cancelled" | "job_failed", ...}}``."""

    done = pyqtSignal(object)
    line = pyqtSignal(str)

    def __init__(self, request: Dict[str, Any], parent: Optional[QObject] = None,
                 python: Optional[str] = None):
        super().__init__(parent)
        self.request = dict(request)
        self.python = python or sys.executable
        self.proc: Optional[QProcess] = None
        self._tmp = tempfile.mkdtemp(prefix="tomogui_call_")
        self._req = os.path.join(self._tmp, "request.json")
        self._res = os.path.join(self._tmp, "result.json")
        self._tail: List[str] = []
        self._buf = ""
        self._cancelled = False
        self._emitted = False

    # ------------------------------------------------------------------
    def start(self) -> "ToolJob":
        with open(self._req, "w") as fh:
            json.dump(self.request, fh)
        p = QProcess(self)
        p.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("HDF5_USE_FILE_LOCKING", "FALSE")
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("TOMOGRAD_LOG_COLOR", "0")
        p.setProcessEnvironment(env)
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._finished)
        p.errorOccurred.connect(self._error)
        self.proc = p
        cmd = session_cmd([self.python, "-m", "tomogui.tomograd_call", self._req, self._res])
        p.start(cmd[0], cmd[1:])
        return self

    def is_running(self) -> bool:
        try:
            return self.proc is not None and self.proc.state() != QProcess.NotRunning
        except RuntimeError:
            return False

    def cancel(self) -> None:
        if self._emitted:
            return
        self._cancelled = True
        if self.proc is not None:
            stop_process(self.proc)

    def wait(self, timeout_ms: int = 60000) -> bool:
        """Block until finished (tests and window close only)."""
        if self.proc is None:
            return True
        return self.proc.waitForFinished(timeout_ms)

    # ------------------------------------------------------------------
    def _read(self):
        try:
            data = bytes(self.proc.readAllStandardOutput()).decode(errors="ignore")
        except RuntimeError:
            return
        text = (self._buf + data).replace("\r", "\n")
        parts = text.split("\n")
        self._buf = parts.pop()
        for ln in parts:
            if ln.strip():
                self._tail = (self._tail + [ln])[-40:]
                self.line.emit(ln)

    def _emit(self, r: Dict[str, Any]):
        if self._emitted:
            return
        self._emitted = True
        try:
            self.done.emit(r)
        finally:
            import shutil
            shutil.rmtree(self._tmp, ignore_errors=True)

    def _finished(self, code, _status):
        self._read()
        if self._buf.strip():
            self._tail.append(self._buf)
        if self._cancelled:
            self._emit(_error("cancelled", "cancelled by the user"))
            return
        try:
            with open(self._res) as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            r = _error("job_failed", f"tomograd helper process ended (exit code {code}) without a result",
                       "see the log lines below; a crash of the GPU driver or running out of memory "
                       "ends the helper this way", log_tail=self._tail[-12:])
        self._emit(r)

    def _error(self, err):
        if err == QProcess.FailedToStart:
            self._emit(_error("job_failed", f"cannot start {self.python}: {self.proc.errorString()}"))


def run_tool(request: Dict[str, Any], done: Callable[[Dict[str, Any]], None],
             parent: Optional[QObject] = None, on_line: Optional[Callable[[str], None]] = None) -> ToolJob:
    job = ToolJob(request, parent)
    job.done.connect(done)
    if on_line is not None:
        job.line.connect(on_line)
    return job.start()
