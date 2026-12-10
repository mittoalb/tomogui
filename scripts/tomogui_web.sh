#!/usr/bin/env bash
# TomoGUI in a web browser (noVNC), reachable over the APS VPN.
#
#   scripts/tomogui_web.sh start     # start, print the URL
#   scripts/tomogui_web.sh stop      # stop everything
#   scripts/tomogui_web.sh status
#
# Runs TomoGUI in a password-protected TigerVNC virtual desktop (Xvnc, VNC
# port only on localhost) and serves it as a web page over HTTPS with noVNC /
# websockify. Open https://<host>:6080/, accept the self-signed
# certificate once, enter the VNC password.
#
# One-time setup:
#   vncpasswd                         # set the VNC password (~/.vnc/passwd)
#   noVNC + websockify + certificate in ~/opt/novnc (see docs: Remote use)
#
# Settings (environment): TOMOGUI_WEB_PORT (6080), TOMOGUI_WEB_SIZE
# (1800x1050), TOMOGUI_VNC_PASSWD (~/.vnc/passwd), TOMOGUI_NOVNC
# (~/opt/novnc), TOMOGUI_ENV (tomogui).

NOVNC="${TOMOGUI_NOVNC:-$HOME/opt/novnc}"
PORT="${TOMOGUI_WEB_PORT:-6080}"
GEOM="${TOMOGUI_WEB_SIZE:-1800x1050}"
VNCPASS="${TOMOGUI_VNC_PASSWD:-$HOME/.vnc/passwd}"
ENV="${TOMOGUI_ENV:-tomogui}"
CONDA_SH="${TOMOGUI_CONDA_SH:-$HOME/conda/anaconda/etc/profile.d/conda.sh}"
STATE="$HOME/.tomogui_web.$(hostname -s)"
LOGDIR="/tmp/tomogui_web.$USER"

running() { [ -f "$STATE" ] && kill -0 "$(head -1 "$STATE")" 2>/dev/null; }

stop() {
    if [ -f "$STATE" ]; then
        # websockify, tomogui, window manager, Xvnc (reverse start order)
        head -4 "$STATE" | tac | while read -r pid; do kill "$pid" 2>/dev/null; done
        rm -f "$STATE"
        echo "TomoGUI web session stopped."
    else
        echo "No TomoGUI web session running."
    fi
}

case "${1:-start}" in
    stop)   stop; exit 0 ;;
    status) if running; then echo "Running: https://$(hostname -f):$(sed -n 5p "$STATE")/"; else echo "Not running."; fi; exit 0 ;;
    start)  ;;
    *)      echo "usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac

if running; then
    echo "Already running: https://$(hostname -f):$(sed -n 5p "$STATE")/  (stop with: $0 stop)"
    exit 1
fi
[ -f "$VNCPASS" ] || { echo "Set a VNC password first:  vncpasswd" >&2; exit 1; }
for f in "$NOVNC/noVNC/vnc.html" "$NOVNC/self.pem" "$NOVNC/self.key" "$NOVNC/pylib/websockify"; do
    [ -e "$f" ] || { echo "Missing $f (noVNC setup, see docs: Remote use)" >&2; exit 1; }
done

# first free X display from :55
D=""
for n in $(seq 55 99); do
    [ -e "/tmp/.X11-unix/X$n" ] || [ -e "/tmp/.X$n-lock" ] || { D=$n; break; }
done
[ -n "$D" ] || { echo "No free X display" >&2; exit 1; }
RFB=$((5900 + D))
mkdir -p "$LOGDIR"

# Start page: open noVNC with the desktop resized to the browser window
# (TigerVNC resizes the virtual screen; text stays sharp) and connect.
cat > "$NOVNC/noVNC/index.html" <<'HTML'
<!DOCTYPE html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=vnc.html?resize=remote&autoconnect=true&reconnect=true&show_dot=true">
<title>TomoGUI</title></head><body><a href="vnc.html?resize=remote&autoconnect=true&reconnect=true">Open TomoGUI</a></body></html>
HTML
# Same default when vnc.html is opened directly (bookmark / history).
sed -i "s/UI.initSetting('resize', 'off');/UI.initSetting('resize', 'remote');/" "$NOVNC/noVNC/app/ui.js"
# openbox: keep the TomoGUI main window maximized (it then follows every
# resize); dialogs and other windows stay as they are.
OBCFG="$LOGDIR/openbox-rc.xml"
cat > "$OBCFG" <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc">
  <applications>
    <application title="TomoGUI" type="normal">
      <maximized>yes</maximized>
    </application>
  </applications>
</openbox_config>
XML

Xvnc ":$D" -geometry "$GEOM" -depth 24 -rfbauth "$VNCPASS" -rfbport "$RFB" \
     -localhost -SecurityTypes VncAuth -AlwaysShared >"$LOGDIR/xvnc.log" 2>&1 &
XPID=$!
sleep 2
kill -0 $XPID 2>/dev/null || { echo "Xvnc failed, see $LOGDIR/xvnc.log" >&2; exit 1; }

DISPLAY=":$D" openbox --config-file "$OBCFG" >"$LOGDIR/wm.log" 2>&1 &
WPID=$!

(
    source "$CONDA_SH" && conda activate "$ENV" || exit 1
    unset QT_QPA_PLATFORM_PLUGIN_PATH      # ~/.bashrc points it at another env
    export DISPLAY=":$D" QT_QPA_PLATFORM=xcb
    export LD_PRELOAD="$CONDA_PREFIX/lib/libfreetype.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    exec tomogui
) >"$LOGDIR/tomogui.log" 2>&1 &
TPID=$!

PYTHONPATH="$NOVNC/pylib" "$HOME/conda/anaconda/envs/$ENV/bin/python" -m websockify \
    --web "$NOVNC/noVNC" --cert "$NOVNC/self.pem" --key "$NOVNC/self.key" --ssl-only \
    "$PORT" "localhost:$RFB" >"$LOGDIR/websockify.log" 2>&1 &
SPID=$!
sleep 2
kill -0 $SPID 2>/dev/null || { echo "websockify failed, see $LOGDIR/websockify.log" >&2; kill $TPID $WPID $XPID 2>/dev/null; exit 1; }

printf '%s\n' "$XPID" "$WPID" "$TPID" "$SPID" "$PORT" > "$STATE"
echo "TomoGUI web session running (display :$D)."
echo "Open:  https://$(hostname -f):$PORT/   (accept the certificate, enter the VNC password)"
echo "Stop:  $0 stop        Logs: $LOGDIR"
