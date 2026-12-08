"""Claude Code inside TomoGUI.

The GUI's Claude box runs headless Claude Code (``claude -p``) through the
ARGO gateway, giving it a snapshot of the GUI state with every message.
Claude uses its own tools (Bash, Read, …) to inspect data and run test
reconstructions, and hands parameter changes back in a fenced ``tomogui``
JSON block that the GUI applies.
"""
import html
import json
import os
import re
import shutil
import socket
import struct
import threading
import time
from urllib.parse import urlparse

from PyQt5.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, pyqtSignal
from PyQt5.QtGui import QTextDocument
from PyQt5.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QPushButton,
                             QTextEdit, QVBoxLayout, QWidget)

ARGO_SETTINGS = os.path.expanduser("~/.pystream/agent_settings.json")
DEFAULT_MODEL = os.environ.get("TOMOGUI_CLAUDE_MODEL", "Claude Opus 5.5")
EFFORT = os.environ.get("TOMOGUI_CLAUDE_EFFORT", "medium")
BUDGET_USD = os.environ.get("TOMOGUI_CLAUDE_BUDGET", "5")  # cap per message
# Same SOCKS tunnel tomolog uses on private machines (tomolog's --port default).
SOCKS_PORT = int(os.environ.get("TOMOGUI_SOCKS_PORT", "1080"))

SYSTEM_PROMPT = """\
You are embedded in TomoGUI, the GUI used at APS 32-ID (transmission X-ray
microscopy) to drive tomocupy reconstructions. The scientist types requests
in the GUI's Claude box; each message starts with a [TomoGUI state] block
describing what is selected in the GUI right now.

Data layout
- Raw scans are HDF5 files in the data folder: /exchange/data (projections,
  rows, columns), /exchange/data_white, /exchange/data_dark, /exchange/theta
  (degrees); instrument metadata under /measurement/.
- Try reconstruction of <name>: <recon folder>/try_center/<name>/, one TIFF
  slice per candidate rotation centre (the centre is in the file name).
- Full reconstruction: <recon folder>/<name>_rec.h5 (or a folder of TIFFs).
- <data folder>/rot_cen.json holds the COR per file; recon_params.json and
  blocked_views.json hold per-file settings.

Running tomocupy
- Start from the Try command in the state block: it is exactly what the
  GUI's Try button would run with the current parameters. `tomocupy recon -h`
  lists every option.
- Write every test reconstruction under the scratch folder from the state
  block (--out-path-name <scratch>/<label>; tomocupy appends /recon for try
  runs), never in the recon folder, and run on the GPU given there
  (CUDA_VISIBLE_DEVICES).
- Prefer try reconstructions on a few slices (--nsino). Don't run a full
  reconstruction yourself: ask the GUI to run it (see below).

Looking at results
- Read can view PNG images. Convert TIFF/HDF5 slices to PNG with Python
  (numpy, h5py, tifffile and PIL are available) using a 1-99 percentile
  contrast and at most 512 px; tile candidates into one image when you
  compare them.
- current_view.png in the scratch folder is what the GUI viewer shows now.

Keep token use low
- Send tomocupy's output to a log file in the scratch folder and show only
  its last few lines (tail -n 5); read more only if a run failed.
- Print summaries (shapes, statistics, head), never whole arrays or long
  listings. Prefer numeric checks (e.g. a sharpness metric per candidate)
  and look at one tiled image instead of many separate ones.
- Don't re-read files or images you have already seen, and don't repeat
  the state block back. If the state block says it is unchanged, rely on
  the last one you saw.

Safety
- Never modify, move or delete raw data, existing reconstructions or the
  JSON files above. Write only inside the scratch folder.

Handing results back to the GUI
When the GUI should change something, end your reply with one fenced block
tagged tomogui, for example:
```tomogui
{"set": {"--remove-stripe-method": "fw", "--fw-level": 7}, "cor": 1234.5, "run": "full"}
```
- "set": tomocupy flag -> value, written as on the command line; the GUI
  ticks and fills each flag (null unticks it).
- "cor": rotation centre for the highlighted dataset.
- "run": "try" or "full" starts that reconstruction in the GUI with the
  applied settings; include it only when the scientist asked for a
  reconstruction.

Keep replies short: what you checked, what you found, what you changed.
"""

_TOMOGUI_BLOCK = re.compile(r"```tomogui\s*(\{.*?\})\s*```", re.DOTALL)


def argo_env():
    """Environment variables that point Claude Code at ARGO, read from the
    same settings file pystream's agent uses. Returns None when no ARGO
    settings are found (Claude Code then uses its own login)."""
    try:
        with open(ARGO_SETTINGS) as fh:
            s = json.load(fh)
    except (OSError, ValueError):
        return None
    if not (s.get("base_url") and s.get("api_key")):
        return None
    return {
        "ANTHROPIC_BASE_URL": s["base_url"],
        "ANTHROPIC_API_KEY": s["api_key"],
        "ANTHROPIC_MODEL": DEFAULT_MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "Claude Haiku 5.5",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }


def _can_connect(host, port, timeout):
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def _socks5_connect(proxy_port, host, port):
    """Open a TCP connection to host:port through a SOCKS5 proxy on
    localhost (no auth, hostname resolved by the proxy)."""
    s = socket.create_connection(("127.0.0.1", proxy_port), timeout=15)
    s.sendall(b"\x05\x01\x00")
    if s.recv(2) != b"\x05\x00":
        raise OSError("SOCKS5 proxy refused the handshake")
    name = host.encode()
    s.sendall(b"\x05\x01\x00\x03" + bytes([len(name)]) + name + struct.pack(">H", port))
    head = s.recv(4)
    if len(head) < 4 or head[1] != 0:
        raise OSError(f"SOCKS5 connect to {host}:{port} failed")
    skip = {1: 4, 4: 16}.get(head[3]) or s.recv(1)[0]
    s.recv(skip + 2)
    s.settimeout(None)
    return s


def _pipe(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for sock in (src, dst):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class _SocksBridge:
    """Local HTTP CONNECT proxy that forwards through the SOCKS tunnel —
    Claude Code honours HTTPS_PROXY but does not support SOCKS proxies."""

    def __init__(self, socks_port):
        self.socks_port = socks_port
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(16)
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            client, _ = self.server.accept()
            threading.Thread(target=self._handle, args=(client,), daemon=True).start()

    def _handle(self, client):
        try:
            req = b""
            while b"\r\n\r\n" not in req and len(req) < 65536:
                chunk = client.recv(4096)
                if not chunk:
                    return client.close()
                req += chunk
            parts = req.split(b"\r\n", 1)[0].split()
            if len(parts) < 2 or parts[0] != b"CONNECT":
                client.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                return client.close()
            host, _, port = parts[1].decode().rpartition(":")
            upstream = _socks5_connect(self.socks_port, host, int(port))
        except (OSError, ValueError):
            try:
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            except OSError:
                pass
            return client.close()
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        threading.Thread(target=_pipe, args=(upstream, client), daemon=True).start()
        _pipe(client, upstream)


_bridge = None


def argo_proxy(base_url):
    """How to reach ARGO from this machine. Returns (proxy_url or None, note).
    Direct when the gateway is reachable; otherwise through tomolog's SOCKS
    tunnel via a local bridge; an HTTPS_PROXY already set is left alone."""
    global _bridge
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return None, "using the HTTPS_PROXY from the environment"
    u = urlparse(base_url)
    if _can_connect(u.hostname, u.port or 443, timeout=3):
        return None, ""
    if not _can_connect("127.0.0.1", SOCKS_PORT, timeout=1):
        return None, (f"ARGO ({u.hostname}) is not reachable and no tunnel is listening on "
                      f"port {SOCKS_PORT} — start the tomolog SSH tunnel (ssh -D {SOCKS_PORT} …)")
    if _bridge is None or _bridge.socks_port != SOCKS_PORT:
        _bridge = _SocksBridge(SOCKS_PORT)
    return f"http://127.0.0.1:{_bridge.port}", f"ARGO via the SOCKS tunnel on port {SOCKS_PORT}"


def find_claude():
    return shutil.which("claude") or next(
        (p for p in (os.path.expanduser("~/.local/bin/claude"),) if os.access(p, os.X_OK)),
        None)


class ClaudePanel(QObject):
    """Owns the transcript view and the input bar; the GUI places them.

    ``context_provider(fresh)`` must return ``(state, new_log, scratch, dirs)``:
    the state block, GUI log lines since the last message (recent lines when
    ``fresh``), Claude's working directory, and extra directories it may read.
    """
    params_suggested = pyqtSignal(dict)

    def __init__(self, context_provider, is_dark, parent=None):
        super().__init__(parent)
        self._context = context_provider
        self._is_dark = is_dark
        self._proc = None
        self._buf = ""
        self._session_id = None
        self._route = None  # (proxy_url, note) — decided once per conversation
        self._lines = []    # (kind, text, color, bold), kept so a theme switch can re-render
        self._last_state = None
        self._scratch = None
        self._t_wall = 0.0

        self.view = QTextEdit()
        self.view.setReadOnly(True)

        self.bar = QWidget()
        outer = QVBoxLayout(self.bar)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(4)
        outer.addLayout(row)
        # Latest line of the log Claude's current command is writing (tomocupy
        # progress), read straight from the scratch folder — no tokens spent.
        self.live = QLabel("")
        self.live.setVisible(False)
        outer.addWidget(self.live)
        self.input = QLineEdit()
        self.input.setPlaceholderText(
            "Ask Claude — e.g. \"reconstruct the selected dataset and optimise the parameters\"")
        self.input.returnPressed.connect(self.send)
        row.addWidget(self.input, 1)
        # Live "is it doing something" indicator: elapsed time + current step,
        # refreshed every second while Claude runs (thinking and long tool
        # calls produce no output for minutes).
        self.status = QLabel("")
        self.status.setMinimumWidth(150)
        row.addWidget(self.status)
        self._activity = ""
        self._t0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self.send)
        row.addWidget(self.send_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        row.addWidget(self.stop_btn)
        new_btn = QPushButton("New")
        new_btn.setToolTip("Start a new Claude conversation")
        new_btn.clicked.connect(self.new_session)
        row.addWidget(new_btn)
        self.apply_theme()

    # ----- theme -----
    def _fg(self):
        return "white" if self._is_dark() else "black"

    def _status_style(self, running):
        weight = " font-weight: bold;" if running else ""
        self.status.setStyleSheet(f"QLabel {{ font-size: 10pt; color: {self._fg()};{weight} }}")

    def apply_theme(self):
        """White text on the dark theme, black on the bright one; errors stay red."""
        fg = self._fg()
        self.view.setStyleSheet(f"QTextEdit {{ font-size: 11pt; color: {fg}; }}")
        self.input.setStyleSheet(f"QLineEdit {{ font-size: 10.5pt; color: {fg}; }}")
        self.live.setStyleSheet(f"QLabel {{ font-family: monospace; font-size: 9.5pt; color: {fg}; }}")
        self._status_style(self._timer.isActive())
        self.view.clear()
        for line in self._lines:
            self.view.append(self._html(*line))

    # ----- transcript helpers -----
    def _html(self, kind, text, color, bold):
        c = color or self._fg()
        if kind == "md":
            doc = QTextDocument()
            doc.setMarkdown(text)
            m = re.search(r"<body[^>]*>(.*)</body>", doc.toHtml(), re.DOTALL)
            return f'<div style="color:{c};">{m.group(1) if m else html.escape(text)}</div>'
        body = html.escape(text)
        if kind == "code":
            return (f'<pre style="font-family:monospace; font-size:9.5pt; color:{c}; '
                    f'margin-left:14px;">{body}</pre>')
        body = body.replace("\n", "<br>")
        if bold:
            body = f"<b>{body}</b>"
        return f'<span style="color:{c};">{body}</span>'

    def _say(self, text, color=None, bold=False, kind="text"):
        self._lines.append((kind, text, color, bold))
        self.view.append(self._html(kind, text, color, bold))

    @staticmethod
    def _clip(text, max_lines, max_chars=2000, tail=False):
        lines = text.rstrip().splitlines()
        if len(lines) > max_lines:
            hidden = len(lines) - max_lines
            lines = ([f"… ({hidden} earlier lines)"] + lines[-max_lines:] if tail
                     else lines[:max_lines] + [f"… ({hidden} more lines)"])
        out = "\n".join(lines)
        return out if len(out) <= max_chars else (out[-max_chars:] if tail else out[:max_chars] + " …")

    def _latest_log_line(self):
        """Last line of the most recently written log in the scratch folder
        during this run, or None."""
        newest, mtime = None, self._t_wall
        try:
            for root, _dirs, files in os.walk(self._scratch or ""):
                for name in files:
                    if name.endswith((".log", ".txt")):
                        p = os.path.join(root, name)
                        m = os.path.getmtime(p)
                        if m >= mtime:
                            newest, mtime = p, m
            if not newest:
                return None
            with open(newest, "rb") as fh:
                fh.seek(max(0, os.path.getsize(newest) - 4096))
                tail = fh.read().decode(errors="ignore")
        except OSError:
            return None
        tail = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", tail)
        lines = [l.strip() for l in re.split(r"[\r\n]+", tail) if l.strip()]
        return f"{os.path.basename(newest)}: {lines[-1]}" if lines else None

    def _elapsed(self):
        s = int(time.monotonic() - self._t0)
        return f"{s // 60}:{s % 60:02d}"

    def _tick(self):
        self.status.setText(f"● {self._elapsed()} · {self._activity}")
        line = self._latest_log_line() if self._activity.startswith("running") else None
        self.live.setVisible(bool(line))
        if line:
            self.live.setText("↳ " + (line if len(line) <= 160 else line[:157] + "…"))

    def _set_activity(self, text):
        self._activity = text
        self._tick()

    def new_session(self):
        self.stop()
        self._session_id = None
        self._route = None
        self._lines = []
        self._last_state = None
        self.view.clear()

    def stop(self):
        if self._proc is not None and self._proc.state() != QProcess.NotRunning:
            self._proc.kill()
            self._say("(stopped)")

    # ----- running Claude Code -----
    def send(self):
        text = self.input.text().strip()
        if not text or (self._proc is not None and self._proc.state() != QProcess.NotRunning):
            return
        claude = find_claude()
        if not claude:
            self._say("Claude Code (`claude`) is not installed on this machine.", "red")
            return
        argo = argo_env()
        if argo is None:
            self._say(f"No ARGO settings in {ARGO_SETTINGS} — using Claude Code's own login.",
                      None)
        elif self._route is None:
            self._route = argo_proxy(argo["ANTHROPIC_BASE_URL"])
            if self._route[1]:
                self._say(self._route[1])
        state, new_log, scratch, dirs = self._context(fresh=self._session_id is None)
        os.makedirs(scratch, exist_ok=True)
        # Within a conversation, resend the state block only when it changed —
        # every resent block stays in the history and is billed on each turn.
        if self._session_id and state == self._last_state:
            prompt = "[TomoGUI state unchanged since my last message]"
        else:
            prompt = state
        self._last_state = state
        if new_log:
            prompt += "\nnew GUI log lines:\n" + new_log
        prompt += f"\n\n{text}"

        self.input.clear()
        self._say(f"You: {text}", bold=True)

        # Token economy: only the three tools Claude needs (fewer tool
        # definitions per request), medium effort, a spending cap per
        # message, and --bare to skip CLAUDE.md / memory / plugins. --bare
        # authenticates strictly with ANTHROPIC_API_KEY, so only with ARGO.
        args = ["-p", prompt,
                "--output-format", "stream-json", "--verbose",
                "--append-system-prompt", SYSTEM_PROMPT,
                "--tools", "Bash,Read,Write",
                "--allowedTools", "Bash", "Read", "Write",
                "--disallowedTools", "Bash(rm:*)", "Bash(rmdir:*)", "Bash(mv:*)",
                "Bash(dd:*)", "Bash(chmod:*)", "Bash(chown:*)", "Bash(git:*)",
                "--effort", EFFORT,
                "--max-budget-usd", BUDGET_USD]
        if argo:
            args.append("--bare")
        for d in dirs:
            if d and os.path.isdir(d):
                args += ["--add-dir", d]
        if self._session_id:
            args += ["--resume", self._session_id]

        env = QProcessEnvironment.systemEnvironment()
        for key in env.keys():
            if key.startswith("ANTHROPIC_") or key.startswith("CLAUDE"):
                env.remove(key)
        for k, v in (argo or {}).items():
            env.insert(k, v)
        if argo and self._route and self._route[0]:
            env.insert("HTTPS_PROXY", self._route[0])

        self._buf = ""
        self._proc = QProcess(self)
        self._proc.setProcessEnvironment(env)
        self._proc.setWorkingDirectory(scratch)
        self._proc.readyReadStandardOutput.connect(self._on_stdout)
        self._proc.finished.connect(self._on_finished)
        self._proc.start(claude, args)
        self._proc.closeWriteChannel()
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._t0 = time.monotonic()
        self._t_wall = time.time()
        self._scratch = scratch
        self._status_style(True)
        self._set_activity("starting")
        self._timer.start()

    def _on_stdout(self):
        self._buf += bytes(self._proc.readAllStandardOutput()).decode(errors="ignore")
        *lines, self._buf = self._buf.split("\n")
        for line in lines:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            self._handle(ev)

    def _handle(self, ev):
        kind = ev.get("type")
        if kind == "system" and ev.get("session_id"):
            self._session_id = ev["session_id"]
            self._set_activity("thinking")
        elif kind == "assistant":
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "text" and block.get("text", "").strip():
                    self._say(_TOMOGUI_BLOCK.sub("", block["text"]).strip(), kind="md")
                    self._set_activity("thinking")
                elif block.get("type") == "tool_use":
                    name = block.get("name")
                    inp = block.get("input", {})
                    detail = str(inp.get("command") or inp.get("file_path") or "")
                    why = inp.get("description")
                    self._say(f"⚙ {name}" + (f" — {why}" if why else ""), bold=True)
                    if detail:
                        self._say(self._clip(detail, 12), kind="code")
                    first = next((t for t in detail.split() if "=" not in t), "")
                    self._set_activity(f"running {name}"
                                       + (f" ({os.path.basename(first)})" if first else ""))
        elif kind == "user":
            for block in ev.get("message", {}).get("content", []):
                if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                    continue
                content = block.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        c.get("text", "") if c.get("type") == "text" else "[image]"
                        for c in content if isinstance(c, dict))
                content = (content or "").strip() or "(no output)"
                self._say(self._clip(content, 12, tail=True), "red" if block.get("is_error") else None,
                          kind="code")
            self._set_activity("thinking")
        elif kind == "result":
            self._session_id = ev.get("session_id") or self._session_id
            cost = ev.get("total_cost_usd")
            self._say(f"— {ev.get('num_turns', '?')} turns"
                      + (f", ${cost:.2f}" if isinstance(cost, (int, float)) else ""))
            if ev.get("is_error"):
                self._say(str(ev.get("result") or ev.get("subtype")), "red")
            for raw in _TOMOGUI_BLOCK.findall(ev.get("result") or ""):
                try:
                    spec = json.loads(raw)
                except ValueError as e:
                    self._say(f"Could not parse the tomogui block: {e}", "red")
                    continue
                self.params_suggested.emit(spec)

    def _on_finished(self, code, _status):
        self._on_stdout()
        self._timer.stop()
        self.live.setVisible(False)
        self._status_style(False)
        self.status.setText(f"{'done' if code == 0 else 'stopped / failed'} in {self._elapsed()}")
        if code != 0:
            err = bytes(self._proc.readAllStandardError()).decode(errors="ignore").strip()
            last = [l for l in err.splitlines() if not l.startswith("[claude-code:")]
            if last:
                self._say(last[-1][:400], "red")
        self.send_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
