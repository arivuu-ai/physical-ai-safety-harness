#!/usr/bin/env bash
# Run the ROS 2 plant in the tripline-ros container. Arguments go to tripline.ros_plant, for example:
#   ros/run.sh --arm cm --fault "drift 0.2m/s" --episodes 5
# Build the image first:  docker build -t tripline-ros:jazzy ros
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
exec docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_LOG_DIR=/tmp/roslog \
  -e CM_LOG="${CM_LOG:-warn}" -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-$((RANDOM % 100 + 1))}" -e PYTHONPATH=/work/src \
  -v "$repo":/work -w /work tripline-ros:jazzy \
  bash -c 'source /opt/ros/jazzy/setup.bash && exec python3 -m tripline.ros_plant "$@"' plant "$@"
