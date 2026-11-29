#!/usr/bin/env bash
set -euo pipefail

LABEL="com.motionlab.experience"
DOMAIN="gui/${UID}"
PLIST_PATH="${HOME}/Library/LaunchAgents/${LABEL}.plist"

launchctl bootout "$DOMAIN/$LABEL" >/dev/null 2>&1 || true
rm -f "$PLIST_PATH"
echo "Kiosk removido. Logs preservados em ${HOME}/Library/Logs/MotionLab."
