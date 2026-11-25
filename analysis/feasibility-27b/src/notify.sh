#!/bin/bash
# Usage: notify.sh "<message>" [priority]. Sends a generic status line to ntfy; never include secrets.
set -a; . /workspace/.env 2>/dev/null; set +a
[ -z "$NTFY_TOPIC" ] && exit 0
curl -s -o /dev/null -m 20 -H "Title: feasibility-27b" -H "Priority: ${2:-default}" -d "$1" "${NTFY_URL:-https://ntfy.sh}/$NTFY_TOPIC" || true
