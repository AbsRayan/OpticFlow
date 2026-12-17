#!/usr/bin/env bash
# Start a fresh local ArduCopter instance for this Gazebo profile.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ap="${ARDUPILOT:-$HOME/drone-sim/ardupilot}"
venv="${AP_VENV:-$HOME/venv-ardupilot}"
if [[ ! -f "$ap/Tools/autotest/sim_vehicle.py" || ! -f "$venv/bin/activate" ]]; then
    echo "Check ARDUPILOT ($ap) and AP_VENV ($venv)." >&2
    exit 1
fi
source "$venv/bin/activate"
cd "$ap"
mkdir -p "$HOME/drone-sim/runs"
run="$(mktemp -d "$HOME/drone-sim/runs/opticflow-sitl-XXXXXXXX")"
echo "SITL logs: $run"
params="$ap/Tools/autotest/default_params"
exec python Tools/autotest/sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON \
    --add-param-file="$params/copter.parm" \
    --add-param-file="$params/gazebo-iris.parm" \
    --add-param-file="$here/opticflow.parm" \
    --console --map -j 2 --use-dir="$run"
