import os
# Default to X11, but keep a platform chosen by the user, e.g.
# QT_QPA_PLATFORM=webgl:port=8080 to use TomoGUI from a web browser.
os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')
# Force Mesa software renderer for SSH X11 forwarding (no GPU/GLX required)
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
os.environ.setdefault('GALLIUM_DRIVER', 'llvmpipe')

import sys
import logging
import traceback
from logging.handlers import RotatingFileHandler
from datetime import datetime
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QSurfaceFormat
from .gui import TomoGUI


def _setup_logging():
    """Route stdout/stderr and uncaught exceptions to ~/.tomogui/logs/tomogui.log."""
    log_dir = os.path.expanduser("~/.tomogui/logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "tomogui.log")

    handler = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=5)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)

    # Capture uncaught exceptions
    def _excepthook(exc_type, exc_value, exc_tb):
        logging.critical(
            "Uncaught exception:\n%s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        )
        sys.__excepthook__(exc_type, exc_value, exc_tb)
    sys.excepthook = _excepthook

    logging.info("=" * 60)
    logging.info("tomogui started at %s (PID %d)", datetime.now().isoformat(), os.getpid())
    return log_path


def _start_freeze_watchdog(app, threshold_s: float = 5.0):
    """Log where the GUI thread is stuck when the window stops responding.

    A Qt timer in the GUI thread updates a heartbeat every 0.5 s; a daemon thread
    checks it and, when it is older than ``threshold_s``, writes the GUI thread's
    stack (and the other threads') to the log once per freeze."""
    import threading
    import time
    from PyQt5.QtCore import QTimer

    gui_ident = threading.get_ident()
    beat = {"t": time.monotonic()}
    timer = QTimer(app)
    timer.timeout.connect(lambda: beat.__setitem__("t", time.monotonic()))
    timer.start(500)
    app._tomogui_heartbeat = timer          # keep a reference

    def watch():
        reported = False
        while True:
            time.sleep(1.0)
            stalled = time.monotonic() - beat["t"]
            if stalled < threshold_s:
                if reported:
                    logging.warning("GUI responsive again after the freeze")
                reported = False
                continue
            if reported:
                continue
            reported = True
            frames = sys._current_frames()
            parts = []
            for ident, frame in frames.items():
                name = next((t.name for t in threading.enumerate() if t.ident == ident), str(ident))
                tag = "GUI thread" if ident == gui_ident else f"thread {name}"
                parts.append(f"--- {tag}:\n" + "".join(traceback.format_stack(frame)))
            logging.warning("GUI frozen for %.0f s; stacks:\n%s", stalled, "\n".join(parts))
            print(f"[tomogui] GUI frozen for {stalled:.0f} s; stack written to ~/.tomogui/logs/tomogui.log",
                  file=sys.__stderr__, flush=True)

    threading.Thread(target=watch, name="tomogui-freeze-watchdog", daemon=True).start()


def main():
   """Main entry point for the application."""
   log_path = _setup_logging()
   print(f"[tomogui] logging to {log_path}")

   # Request OpenGL 2.1 (no profile) before QApplication — this is the minimum
   # VisPy needs and is reliably supported by Mesa software rendering over
   # SSH X11 forwarding.  Qt5 defaults to 3.x core profile which fails.
   fmt = QSurfaceFormat()
   fmt.setVersion(2, 1)
   fmt.setProfile(QSurfaceFormat.NoProfile)
   QSurfaceFormat.setDefaultFormat(fmt)

   app = QApplication(sys.argv)
   gui = TomoGUI()
   gui.show()
   if os.environ.get("TOMOGUI_FREEZE_WATCHDOG", "1") != "0":
       _start_freeze_watchdog(app, float(os.environ.get("TOMOGUI_FREEZE_SECONDS", "5")))
   sys.exit(app.exec_())

if __name__ == "__main__":
   main()