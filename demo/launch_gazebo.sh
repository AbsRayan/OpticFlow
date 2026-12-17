#!/usr/bin/env bash
# Gazebo Harmonic with the downward camera and the textured ground plane.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
plugin="${ARDUPILOT_GAZEBO:-$HOME/drone-sim/ardupilot_gazebo}"
assets="$here/camera_assets"
if [[ ! -f "$plugin/build/libArduPilotPlugin.so" || ! -d "$plugin/models/iris_with_standoffs" ]]; then
    echo "Missing ArduPilotPlugin or Iris model. Check ARDUPILOT_GAZEBO ($plugin)." >&2
    exit 1
fi
export GZ_VERSION=harmonic
export GZ_SIM_SYSTEM_PLUGIN_PATH="$plugin/build:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
export GZ_SIM_RESOURCE_PATH="$assets/models:$assets/worlds:$plugin/models:$plugin/worlds:${GZ_SIM_RESOURCE_PATH:-}"
exec gz sim -v 3 -r "$@" "$assets/worlds/flow_rich.sdf"
