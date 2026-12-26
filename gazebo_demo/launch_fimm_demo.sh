#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Source ROS 2 Jazzy + Gazebo Harmonic bindings
set +u
source /opt/ros/jazzy/setup.bash
set -u

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"

exec "${ROOT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/fimm_demo.py" "$@"
