"""End-to-end launch test: the full stack drives the robot to the goal.

Starts diffbot_sim + path_follower + safety_filter (no RViz) on a short
L-shaped path and checks, through ROS topics only, that
  * /follower/goal_reached becomes True within the time limit,
  * the robot really is at the goal (ground truth, not its own odometry),
  * the cross-track error stayed small.
"""
import math
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import pytest
import rclpy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64

GOAL = (1.5, 1.0)
PARAMS = {
    "waypoints": [0.0, 0.0, 1.5, 0.0, GOAL[0], GOAL[1]],
    "max_linear_speed": 0.5,
}


@pytest.mark.launch_test
def generate_test_description():
    nodes = [
        launch_ros.actions.Node(package="diffbot_control", executable="diffbot_sim", name="diffbot_sim",
                                parameters=[{"obstacles": [4.5, 1.0, 0.3]}]),
        launch_ros.actions.Node(package="diffbot_control", executable="path_follower", name="path_follower",
                                parameters=[PARAMS]),
        launch_ros.actions.Node(package="diffbot_control", executable="safety_filter", name="safety_filter"),
    ]
    return launch.LaunchDescription(nodes + [launch_testing.actions.ReadyToTest()])


class TestReachesGoal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def test_goal_reached(self):
        node = rclpy.create_node("goal_checker")
        state = {"done": False, "gt": None, "max_cte": 0.0}
        node.create_subscription(Bool, "follower/goal_reached",
                                 lambda m: state.__setitem__("done", state["done"] or m.data), 10)
        node.create_subscription(Odometry, "ground_truth",
                                 lambda m: state.__setitem__("gt", m.pose.pose.position), 10)
        node.create_subscription(Float64, "follower/cross_track_error",
                                 lambda m: state.__setitem__("max_cte", max(state["max_cte"], m.data)), 10)
        try:
            deadline = time.time() + 60.0
            while time.time() < deadline and not state["done"]:
                rclpy.spin_once(node, timeout_sec=0.1)
            self.assertTrue(state["done"], "goal not reached within 60 s")
            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.1)
            gt = state["gt"]
            self.assertIsNotNone(gt)
            self.assertLess(math.hypot(gt.x - GOAL[0], gt.y - GOAL[1]), 0.10)
            self.assertLess(state["max_cte"], 0.15)
        finally:
            node.destroy_node()
