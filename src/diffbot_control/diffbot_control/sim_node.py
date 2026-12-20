"""ROS 2 wrapper around :class:`diffbot_control.core.sim.DiffDriveSim`.

Lets the whole stack (odometry, TF, LiDAR, IMU, controllers, RViz) run on any
machine without Gazebo, and is what the integration test drives.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu, JointState, LaserScan
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .core.kinematics import DiffDriveGeometry, Pose2D
from .core.pid import PIDGains
from .core.sim import DiffDriveSim, SimConfig, World


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class DiffbotSimNode(Node):
    def __init__(self) -> None:
        super().__init__("diffbot_sim")
        p = self.declare_parameter
        self.rate = p("rate", 50.0).value
        self.scan_rate = p("scan_rate", 10.0).value
        self.cmd_timeout = p("cmd_timeout", 0.5).value
        self.odom_frame = p("odom_frame", "odom").value
        self.base_frame = p("base_frame", "base_footprint").value
        self.laser_frame = p("laser_frame", "laser_link").value
        self.imu_frame = p("imu_frame", "imu_link").value
        geo = DiffDriveGeometry(p("wheel_radius", 0.05).value, p("wheel_separation", 0.30).value)
        gains = p("wheel_pid", [0.49, 13.85, 0.0]).value
        obstacles = list(p("obstacles", [4.5, 1.0, 0.3]).value)
        arena = tuple(p("arena", [-1.0, 6.0, -3.0, 4.0]).value)
        start = p("start_pose", [0.0, 0.0, 0.0]).value

        cfg = SimConfig(
            geometry=geo,
            wheel_gains=PIDGains(*gains),
            right_wheel_radius_error=p("right_wheel_radius_error", 0.0).value,
            gyro_weight=p("gyro_weight", 0.0).value,
            world=World(arena=arena, obstacles=[tuple(obstacles[i:i + 3]) for i in range(0, len(obstacles) - 2, 3)]),
            seed=p("seed", 0).value,
        )
        self.sim = DiffDriveSim(cfg, Pose2D(*start))
        self.lidar_offset_x = p("lidar_offset_x", 0.10).value  # must match the URDF

        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.gt_pub = self.create_publisher(Odometry, "ground_truth", 10)
        self.js_pub = self.create_publisher(JointState, "joint_states", 10)
        self.scan_pub = self.create_publisher(LaserScan, "scan", 10)
        self.imu_pub = self.create_publisher(Imu, "imu", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, "world_markers", latched)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)

        self.last_cmd_time = None
        self.dt = 1.0 / self.rate
        self.create_timer(self.dt, self.on_tick)
        self.create_timer(1.0 / self.scan_rate, self.on_scan)
        self.publish_world_markers()
        self.get_logger().info(
            f"diffbot_sim running at {self.rate:.0f} Hz, wheel PID {gains}, "
            f"{len(cfg.world.obstacles)} obstacles"
        )

    # ------------------------------------------------------------- callbacks
    def on_cmd(self, msg: Twist) -> None:
        self.sim.set_cmd(msg.linear.x, msg.angular.z)
        self.last_cmd_time = self.get_clock().now()

    def on_tick(self) -> None:
        now = self.get_clock().now()
        if self.last_cmd_time is not None:
            if (now - self.last_cmd_time).nanoseconds * 1e-9 > self.cmd_timeout:
                self.sim.set_cmd(0.0, 0.0)  # fail-safe: stale command -> stop
        self.sim.step(self.dt)
        stamp = now.to_msg()

        pose, odom = self.sim.odom.pose, self.sim.odom
        self.odom_pub.publish(self.make_odom(stamp, pose, odom.v, odom.w))
        gt = self.sim.true_pose
        self.gt_pub.publish(self.make_odom(stamp, gt, self.sim.true_v, self.sim.true_w))

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x, t.transform.translation.y = pose.x, pose.y
        q = yaw_to_quat(pose.theta)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        self.tf.sendTransform(t)

        js = JointState()
        js.header.stamp = stamp
        js.name = ["left_wheel_joint", "right_wheel_joint"]
        js.position = list(self.sim.encoder_angles())
        js.velocity = [self.sim.left.motor.w, self.sim.right.motor.w]
        self.js_pub.publish(js)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.imu_frame
        imu.orientation_covariance[0] = -1.0  # orientation not provided
        imu.angular_velocity.z = self.sim.last_gyro
        imu.angular_velocity_covariance[8] = self.sim.cfg.gyro_noise_std ** 2
        self.imu_pub.publish(imu)

    def on_scan(self) -> None:
        lc = self.sim.cfg.lidar
        # Ray-cast from the LiDAR mount point, not the robot centre.
        p = self.sim.true_pose
        saved = Pose2D(p.x, p.y, p.theta)
        self.sim.true_pose = Pose2D(
            p.x + self.lidar_offset_x * math.cos(p.theta), p.y + self.lidar_offset_x * math.sin(p.theta), p.theta
        )
        ranges = self.sim.scan()
        self.sim.true_pose = saved

        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.laser_frame
        msg.angle_min = lc.angle_min
        msg.angle_increment = (lc.angle_max - lc.angle_min) / lc.num_beams
        msg.angle_max = lc.angle_min + msg.angle_increment * (lc.num_beams - 1)
        msg.scan_time = 1.0 / self.scan_rate
        msg.range_min, msg.range_max = lc.range_min, lc.range_max
        msg.ranges = np.asarray(ranges, dtype=float).tolist()
        self.scan_pub.publish(msg)

    # --------------------------------------------------------------- helpers
    def make_odom(self, stamp, pose: Pose2D, v: float, w: float) -> Odometry:
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = self.odom_frame
        o.child_frame_id = self.base_frame
        o.pose.pose.position.x, o.pose.pose.position.y = pose.x, pose.y
        q = yaw_to_quat(pose.theta)
        o.pose.pose.orientation.x, o.pose.pose.orientation.y = q[0], q[1]
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = q[2], q[3]
        o.twist.twist.linear.x, o.twist.twist.angular.z = v, w
        return o

    def publish_world_markers(self) -> None:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for i, (x, y, r) in enumerate(self.sim.cfg.world.obstacles):
            m = Marker()
            m.header.frame_id = self.odom_frame
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = "obstacles", i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.15
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2 * r
            m.scale.z = 0.3
            m.color.r, m.color.g, m.color.b, m.color.a = 0.8, 0.3, 0.2, 0.9
            arr.markers.append(m)
        xmin, xmax, ymin, ymax = self.sim.cfg.world.arena
        walls = Marker()
        walls.header.frame_id = self.odom_frame
        walls.header.stamp = stamp
        walls.ns, walls.id, walls.type, walls.action = "arena", 0, Marker.LINE_STRIP, Marker.ADD
        walls.pose.orientation.w = 1.0
        walls.scale.x = 0.05
        walls.color.r = walls.color.g = walls.color.b = 0.6
        walls.color.a = 1.0
        for x, y in [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)]:
            walls.points.append(Point(x=x, y=y, z=0.0))
        arr.markers.append(walls)
        self.marker_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DiffbotSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
