# Full environment: ROS 2 Jazzy + Gazebo Harmonic + RViz + slam_toolbox.
#   docker build -t diffbot -f docker/Dockerfile .
#   docker run --rm -it diffbot ros2 launch diffbot_bringup sim_lite.launch.py rviz:=false
FROM osrf/ros:jazzy-desktop-full

RUN apt-get update && apt-get install -y --no-install-recommends ros-jazzy-slam-toolbox \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
COPY src ./src
RUN . /opt/ros/jazzy/setup.sh && colcon build --event-handlers console_direct-

RUN printf '#!/bin/bash\nset -e\nsource /opt/ros/jazzy/setup.bash\nsource /ws/install/setup.bash\nexec "$@"\n' > /entrypoint.sh \
    && chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
