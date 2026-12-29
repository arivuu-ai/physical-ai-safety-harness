# ROS 2 Jazzy with Nav2, for running the factory-floor scenario against a real navigation stack.
# No simulator is installed: tripline's own environment is the plant, published as ROS topics.
FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-navigation2 \
      ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
WORKDIR /work
