#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
LABEL="com.motionlab.experience"
DOMAIN="gui/${UID}"
AGENT_DIR="${HOME}/Library/LaunchAgents"
LOG_DIR="${HOME}/Library/Logs/MotionLab"
PLIST_PATH="${AGENT_DIR}/${LABEL}.plist"
UV_PATH="$(command -v uv || true)"

if [[ -z "$UV_PATH" ]]; then
  echo "uv não encontrado no PATH. Instale uv e execute novamente." >&2
  exit 1
fi

mkdir -p "$AGENT_DIR" "$LOG_DIR"
python3 - "$SCRIPT_DIR/com.motionlab.experience.plist.template" "$PLIST_PATH" "$REPO_ROOT" "$UV_PATH" "$LOG_DIR" <<'PY'
import html
import pathlib
import sys

template, destination, repo, uv, logs = sys.argv[1:]
content = pathlib.Path(template).read_text(encoding="utf-8")
for token, value in {
    "__REPO_ROOT__": repo,
    "__UV_PATH__": uv,
    "__PATH__": f"{pathlib.Path(uv).parent}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    "__LOG_DIR__": logs,
}.items():
    content = content.replace(token, html.escape(value, quote=True))
pathlib.Path(destination).write_text(content, encoding="utf-8")
PY

chmod 644 "$PLIST_PATH"
launchctl bootout "$DOMAIN/$LABEL" >/dev/null 2>&1 || true
launchctl bootstrap "$DOMAIN" "$PLIST_PATH"

echo "Kiosk instalado y cargado. Estado: launchctl print ${DOMAIN}/${LABEL}"
echo "Logs: ${LOG_DIR}/kiosk.log (watchdog), launchd.out.log y launchd.err.log"
