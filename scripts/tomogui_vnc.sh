#!/usr/bin/env bash
# Run TomoGUI as a VNC server (Qt's built-in VNC platform) so it can be used
# from a remote computer with any VNC viewer, e.g. over the APS VPN.
#
#   scripts/tomogui_vnc.sh [port] [WIDTHxHEIGHT]      # default 5999 1800x1050
#
# On the remote computer (Qt's VNC server has NO password: always tunnel):
#   ssh -L 5999:localhost:5999 usertxm@<this host>
#   then point a VNC viewer at localhost:5999
#   (macOS: Finder > Go > Connect to Server > vnc://localhost:5999)
PORT="${1:-5999}"
SIZE="${2:-1800x1050}"
ENV="${TOMOGUI_ENV:-tomogui}"
CONDA_SH="${TOMOGUI_CONDA_SH:-$HOME/conda/anaconda/etc/profile.d/conda.sh}"
source "$CONDA_SH" && conda activate "$ENV" || exit 1
# ~/.bashrc points QT_QPA_PLATFORM_PLUGIN_PATH at another env's Qt plugins.
unset QT_QPA_PLATFORM_PLUGIN_PATH
# PyQt5's vnc/webgl plugins pull in the system harfbuzz, which needs the
# env's newer FreeType (FT_Get_Colorline_Stops); load that one first.
export LD_PRELOAD="$CONDA_PREFIX/lib/libfreetype.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export QT_QPA_PLATFORM="vnc:size=${SIZE}:port=${PORT}"
echo "TomoGUI VNC server on port ${PORT} (${SIZE}). Tunnel it: ssh -L ${PORT}:localhost:${PORT} $USER@$(hostname -f)"
exec tomogui
