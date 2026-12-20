"""Whole stack without Gazebo: lightweight sim + follower + safety filter (+ RViz).

    ros2 launch diffbot_bringup sim_lite.launch.py
    ros2 launch diffbot_bringup sim_lite.launch.py rviz:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = LaunchConfiguration("params_file")
    desc = FindPackageShare("diffbot_description")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([FindPackageShare("diffbot_control"), "config", "demo.yaml"]),
        ),
        IncludeLaunchDescription(PathJoinSubstitution([desc, "launch", "description.launch.py"])),
        Node(package="diffbot_control", executable="diffbot_sim", name="diffbot_sim",
             parameters=[params], output="screen"),
        Node(package="diffbot_control", executable="path_follower", name="path_follower",
             parameters=[params], output="screen"),
        Node(package="diffbot_control", executable="safety_filter", name="safety_filter",
             parameters=[params], output="screen"),
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", PathJoinSubstitution([desc, "rviz", "diffbot.rviz"])],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
