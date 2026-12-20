"""Velocity safety filter: cmd_vel_nav + scan -> cmd_vel.

Fail-safe behaviour: if no scan has arrived within ``scan_timeout`` seconds,
forward/backward motion is blocked (rotation still passes through).
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64

from .core.safety import SafetyConfig, filter_cmd


class SafetyFilterNode(Node):
    def __init__(self) -> None:
        super().__init__("safety_filter")
        p = self.declare_parameter
        self.cfg = SafetyConfig(
            stop_distance=p("stop_distance", 0.35).value,
            slow_distance=p("slow_distance", 0.80).value,
            half_sector=math.radians(p("half_sector_deg", 30.0).value),
        )
        self.scan_timeout = p("scan_timeout", 0.5).value
        self.ranges: np.ndarray | None = None
        self.angles: np.ndarray | None = None
        self.last_scan = None
        self.stopped = False

        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.dist_pub = self.create_publisher(Float64, "safety/nearest_obstacle", 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(Twist, "cmd_vel_nav", self.on_cmd, 10)

    def on_scan(self, msg: LaserScan) -> None:
        self.ranges = np.asarray(msg.ranges, dtype=float)
        self.angles = msg.angle_min + msg.angle_increment * np.arange(len(msg.ranges))
        self.last_scan = self.get_clock().now()

    def on_cmd(self, msg: Twist) -> None:
        out = Twist()
        out.angular.z = msg.angular.z
        fresh = (
            self.last_scan is not None
            and (self.get_clock().now() - self.last_scan).nanoseconds * 1e-9 <= self.scan_timeout
        )
        if not fresh:
            out.linear.x = 0.0
            self.get_logger().warn("no recent scan: blocking linear motion", throttle_duration_sec=2.0)
        else:
            v, _, d = filter_cmd(msg.linear.x, msg.angular.z, self.ranges, self.angles, self.cfg)
            out.linear.x = v
            if math.isfinite(d):
                self.dist_pub.publish(Float64(data=d))
            blocked = msg.linear.x != 0.0 and v == 0.0
            if blocked and not self.stopped:
                self.get_logger().warn(f"obstacle at {d:.2f} m: stopping")
            self.stopped = blocked
        self.pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SafetyFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
