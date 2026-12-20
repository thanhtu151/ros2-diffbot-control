"""Pure-pursuit path follower node.

Subscribes  : odom (nav_msgs/Odometry), follower/set_path (nav_msgs/Path)
Publishes   : cmd_vel_nav (geometry_msgs/Twist) -> goes through safety_filter
              follower/path, follower/lookahead, follower/goal_reached,
              follower/cross_track_error
"""
from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float64

from .core.kinematics import Pose2D
from .core.pid import PIDGains
from .core.pure_pursuit import PurePursuit, PurePursuitConfig, cross_track_error


def quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathFollowerNode(Node):
    def __init__(self) -> None:
        super().__init__("path_follower")
        p = self.declare_parameter
        self.frame_id = p("frame_id", "odom").value
        rate = p("rate", 20.0).value
        flat = list(p("waypoints", [0.0, 0.0, 2.0, 0.0, 3.0, 1.0, 3.0, 3.0, 0.0, 3.0]).value)
        hg = p("heading_pid", [2.5, 0.0, 0.1]).value
        self.cfg = PurePursuitConfig(
            lookahead=p("lookahead", 0.4).value,
            max_linear_speed=p("max_linear_speed", 0.5).value,
            max_angular_speed=p("max_angular_speed", 1.5).value,
            goal_tolerance=p("goal_tolerance", 0.05).value,
            slowdown_distance=p("slowdown_distance", 0.6).value,
            max_lateral_accel=p("max_lateral_accel", 0.4).value,
            rotate_in_place_angle=math.radians(p("rotate_in_place_deg", 60.0).value),
            heading_gains=PIDGains(*hg),
        )
        self.dt = 1.0 / rate
        self.pose: Pose2D | None = None
        self.controller: PurePursuit | None = None
        self.path_pts: list[tuple[float, float]] = []

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel_nav", 10)
        self.path_pub = self.create_publisher(Path, "follower/path", latched)
        self.goal_pub = self.create_publisher(Bool, "follower/goal_reached", latched)
        self.la_pub = self.create_publisher(PointStamped, "follower/lookahead", 10)
        self.cte_pub = self.create_publisher(Float64, "follower/cross_track_error", 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(Path, "follower/set_path", self.on_set_path, 10)
        self.create_timer(self.dt, self.on_tick)

        if len(flat) >= 4:
            self.set_path([(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)])

    def set_path(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            self.get_logger().warn("ignoring path with fewer than 2 points")
            return
        self.path_pts = pts
        self.controller = PurePursuit(pts, self.cfg)
        self.goal_pub.publish(Bool(data=False))
        msg = Path()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)
        self.get_logger().info(f"new path with {len(pts)} waypoints, goal {pts[-1]}")

    def on_set_path(self, msg: Path) -> None:
        self.set_path([(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses])

    def on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self.pose = Pose2D(msg.pose.pose.position.x, msg.pose.pose.position.y, quat_to_yaw(q))

    def on_tick(self) -> None:
        if self.pose is None or self.controller is None:
            return
        was_done = self.controller.done
        out = self.controller.compute(self.pose, self.dt)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = out.v, out.w
        self.cmd_pub.publish(cmd)

        la = PointStamped()
        la.header.frame_id = self.frame_id
        la.header.stamp = self.get_clock().now().to_msg()
        la.point.x, la.point.y = out.target
        self.la_pub.publish(la)
        self.cte_pub.publish(Float64(data=cross_track_error(self.path_pts, self.pose.x, self.pose.y)))

        if out.goal_reached and not was_done:
            self.goal_pub.publish(Bool(data=True))
            self.get_logger().info(
                f"goal reached at ({self.pose.x:.3f}, {self.pose.y:.3f})"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PathFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
