#!/usr/bin/env bash
# Local SITL only. The operator controls arming, takeoff and LOITER entry.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || -z "$1" || "$1" == -* ]]; then
    echo "Usage: bash demo/launch_pi_sender.sh PI_ADDRESS [LOITER_SECONDS]" >&2
    exit 2
fi
duration="${2:-60}"
if [[ ! "$duration" =~ ^[1-9][0-9]{0,3}$ ]] || ((duration > 1800)); then
    echo "LOITER_SECONDS must be an integer from 1 to 1800." >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py="${AP_VENV:-$HOME/venv-ardupilot}/bin/python"
if [[ ! -x "$py" ]]; then
    echo "Missing $py. Set AP_VENV to the ArduPilot Python environment." >&2
    exit 1
fi
mkdir -p "$HOME/drone-sim/runs"
run="$(mktemp -d "$HOME/drone-sim/runs/opticflow-link-XXXXXXXX")"
echo "Bridge logs: $run"
echo "LOITER: $duration simulation seconds, then LAND. Keep all processes running until disarmed."

pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$py" -u -m demo.fc_attitude_bridge --output "$run" --attitude-rate-hz 250 \
    --loiter-seconds "$duration" >"$run/bridge.log" 2>&1 &
pids+=("$!")
/usr/bin/python3 -u -m demo.range_forwarder >"$run/range.log" 2>&1 &
pids+=("$!")
/usr/bin/python3 -u -m demo.live_pi5 --export-pi "$1" --attitude-shift-ms 1 --output "$run" &
pids+=("$!")
# Report early bridge/relay failures instead of waiting for a camera timeout.
if ! wait -n "${pids[@]}"; then
    tail -n 8 "$run/bridge.log" "$run/range.log" >&2
    exit 1
fi
