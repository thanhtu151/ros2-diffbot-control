# ROS 2 Differential-Drive Robot: Control & Simulation

[![ci](https://github.com/thanhtu151/ros2-diffbot-control/actions/workflows/ci.yml/badge.svg)](https://github.com/thanhtu151/ros2-diffbot-control/actions/workflows/ci.yml)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-blue) ![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-orange) ![License MIT](https://img.shields.io/badge/license-MIT-green)

A complete, tested control stack for a differential-drive mobile robot in **ROS 2 Jazzy**:
GA-tuned wheel PID on a DC-motor model, encoder odometry with gyro fusion,
pure-pursuit path following, a LiDAR safety filter, a URDF robot for
**Gazebo Harmonic**, and SLAM with `slam_toolbox`.

Everything runs in two modes that share the same controller nodes:

| Mode | Command | Needs |
|---|---|---|
| Lightweight sim (motor dynamics, encoders, LiDAR ray-casting, IMU) | `ros2 launch diffbot_bringup sim_lite.launch.py` | ROS 2 only |
| Gazebo Harmonic (physics, gpu_lidar, IMU) | `ros2 launch diffbot_bringup gazebo.launch.py` | `ros_gz` |
| Either + live mapping | `ros2 launch diffbot_bringup slam.launch.py [sim:=gazebo]` | `slam_toolbox` |

![path tracking](docs/path_tracking.png)

## Architecture

```mermaid
flowchart LR
    PF[path_follower<br/>pure pursuit + heading PID] -- /cmd_vel_nav --> SF[safety_filter<br/>LiDAR slow-down / stop]
    SF -- /cmd_vel --> SIM
    subgraph SIM [diffbot_sim  or  Gazebo + ros_gz_bridge]
        IK[inverse kinematics] --> WPID[wheel PID x2] --> M[DC motor model] --> ENC[encoders] --> ODO[odometry + gyro]
    end
    SIM -- /odom, /tf --> PF
    SIM -- /scan --> SF
    SIM -- /scan, /tf --> SLAM[slam_toolbox]
    SIM -- /joint_states --> RSP[robot_state_publisher]
```

The control algorithms live in `diffbot_control/core/` with **no ROS imports**,
so they are unit-tested with plain `pytest` and reused by the offline tools.
The ROS nodes are thin wrappers that handle parameters, topics and TF.

## Packages

| Package | Contents |
|---|---|
| `diffbot_description` | xacro URDF (2 driven wheels, 2 casters, LiDAR, IMU), Gazebo plugins, arena world, bridge config, RViz config |
| `diffbot_control` | `core/` library (PID, kinematics, odometry, pure pursuit, safety, DC motor, GA tuner, 2-D sim) and nodes `diffbot_sim`, `path_follower`, `safety_filter`, CLI `ga_tune` |
| `diffbot_bringup` | launch files for the three modes, SLAM config, end-to-end launch test |

## Quick start

**Native (Ubuntu 24.04 + ROS 2 Jazzy)**

```bash
mkdir -p ~/diffbot_ws/src && cd ~/diffbot_ws/src
git clone https://github.com/thanhtu151/ros2-diffbot-control.git
cd ~/diffbot_ws
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install && source install/setup.bash

ros2 launch diffbot_bringup sim_lite.launch.py      # RViz opens, robot follows the path
ros2 launch diffbot_bringup gazebo.launch.py        # same controllers in Gazebo
```

**Docker**

```bash
docker build -t diffbot -f docker/Dockerfile .
docker run --rm -it diffbot ros2 launch diffbot_bringup sim_lite.launch.py rviz:=false
```

**Things to try**

```bash
# Send a new path at runtime
ros2 topic pub --once /follower/set_path nav_msgs/msg/Path "{header: {frame_id: odom}, poses: [
  {pose: {position: {x: 0.0, y: 0.0}}}, {pose: {position: {x: 2.0, y: 2.0}}}]}"

# Make odometry drift (1 % bigger right wheel), then fix it with the gyro
ros2 launch diffbot_bringup sim_lite.launch.py   # edit config/demo.yaml:
#   right_wheel_radius_error: 0.01   gyro_weight: 0.98

# Re-tune the wheel PID with the genetic algorithm
ros2 run diffbot_control ga_tune --plot ga_pid.png
```

## Results

All numbers come from `python3 tools/make_figures.py`, which runs the same
`core` code as the ROS nodes (fixed seeds, reproducible).

**Path tracking** on the L-shaped path above (0.5 m/s max, look-ahead 0.4 m),
measured against the *ground-truth* pose:

| case | time to goal [s] | mean CTE [m] | max CTE [m] | final error vs. true goal [m] |
|---|---|---|---|---|
| ideal wheels, encoder odometry | 18.4 | 0.011 | 0.105 | 0.049 |
| right wheel +1 % radius, encoder odometry | 18.4 | 0.182 | 0.614 | 0.614 |
| right wheel +1 % radius, encoder + gyro (w=0.98) | 18.4 | 0.029 | 0.085 | 0.099 |

A 1 % wheel-radius error is enough to put the robot 0.6 m off target after
~10 m, because heading error integrates into position error. Blending the
gyro yaw rate into the heading update (complementary filter) cuts that by ~6x.
The remaining error comes from gyro bias and is what SLAM / loop closure fixes.

**GA-tuned wheel PID** (speed step 0 → 20 rad/s, then a 0.3 N·m load at 0.5 s,
with 0.3 rad/s measurement noise):

![GA PID](docs/ga_pid.png)

|  | ITAE | overshoot | settling (2 %) | cost |
|---|---|---|---|---|
| GA-tuned (kp 0.49, ki 13.85, kd 0) | 0.129 | 1.5 % | 0.06 s | 0.398 |
| baseline (kp 0.3, ki 3, kd 0) | 0.605 | 0 % | 0.43 s | 0.705 |

The GA drove `kd` to zero: with a mechanically dominated first-order plant and
noisy speed measurement, derivative action only adds chatter, so the
effort term in the cost function penalises it.

The Gazebo launch was checked headless: the robot completes the same path and
`path_follower` reports the goal reached at (0.049, 3.000).
`slam.launch.py` is not covered by automated tests yet.

## Design notes

* **Wheel PID** (`core/pid.py`): derivative on measurement (no kick on setpoint
  steps), first-order filter on the D term, anti-windup by conditional
  integration, output clamped to the supply voltage.
* **DC motor** (`core/motor.py`): electrical + mechanical state-space model,
  RK4 at 0.25 ms internally so the ~2.5 ms electrical time constant stays stable.
* **Odometry** (`core/kinematics.py`): exact arc integration instead of Euler,
  optional gyro blend for heading; encoders are quantised to 4096 CPR in sim.
* **Pure pursuit** (`core/pure_pursuit.py`): monotonic progress along the path,
  look-ahead point from circle/segment intersection, curvature-based speed
  limit (max lateral acceleration), slow-down near the goal, and an in-place
  rotation mode with a heading PID (hysteresis 60°/30°) when the target is behind.
* **Safety filter** (`core/safety.py`): checks a ±30° cone in the driving
  direction, scales speed linearly between 0.8 m and 0.35 m, always allows
  rotation, and blocks translation if the scan is older than 0.5 s (fail-safe).
* **GA tuner** (`core/ga_tuner.py`): tournament selection, BLX-α crossover,
  Gaussian mutation, elitism; cost = ITAE + overshoot + control-effort terms.

## Tests

```bash
colcon test && colcon test-result --verbose
```

41 tests, run in CI on every push:

* unit tests for PID, kinematics, odometry, pure pursuit, safety filter, motor model, GA;
* closed-loop tests (controller + motor dynamics + encoders reach the goal; gyro fusion reduces drift);
* URDF tests (`xacro` expands, `check_urdf` passes, geometry matches the controller parameters);
* an end-to-end `launch_testing` test that starts the three nodes and checks
  through ROS topics that the robot reaches the goal (ground truth within 10 cm).

## Background

I'm a mechatronics engineer (B.Eng. HCMUT 2024, M.Eng. in progress). This repo
is a compact, runnable sample written for my portfolio; it is not code from
an employer. Related earlier work, not included here:

* a SLAM mobile robot with ROS + Gazebo (LiDAR, wheel encoders, IMU);
* a paper on GA-based PID tuning — the idea behind `ga_tune`;
* ROS 2 R&D on autonomous drones at my current job (proprietary).

## Roadmap

- [ ] Nav2 integration (use `safety_filter` as a velocity smoother stage)
- [ ] EKF (`robot_localization`) instead of the complementary filter
- [ ] C++ port of the wheel controller as a `ros2_control` hardware interface

## License

MIT
