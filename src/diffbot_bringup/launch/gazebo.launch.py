"""Gazebo Harmonic + ros_gz_bridge + follower + safety filter (+ RViz).

    ros2 launch diffbot_bringup gazebo.launch.py
    ros2 launch diffbot_bringup gazebo.launch.py headless:=true rviz:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    desc = FindPackageShare("diffbot_description")
    params = LaunchConfiguration("params_file")
    world = PathJoinSubstitution([desc, "worlds", "arena.sdf"])
    # "-r" starts the simulation immediately, "-s" runs the server only (no GUI).
    gz_args = PythonExpression(["'-r ' + ('-s ' if '", LaunchConfiguration("headless"), "' == 'true' else '') + '", world, "'"])
    sim_time = {"use_sim_time": True}

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([FindPackageShare("diffbot_control"), "config", "demo.yaml"]),
        ),
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
        ),
        IncludeLaunchDescription(
            PathJoinSubstitution([desc, "launch", "description.launch.py"]),
            launch_arguments={"use_gazebo": "true", "use_sim_time": "true"}.items(),
        ),
        Node(package="ros_gz_sim", executable="create", output="screen",
             arguments=["-topic", "robot_description", "-name", "diffbot", "-z", "0.02"]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[{"config_file": PathJoinSubstitution([desc, "config", "gz_bridge.yaml"])}, sim_time]),
        Node(package="diffbot_control", executable="path_follower", name="path_follower",
             parameters=[params, sim_time], output="screen"),
        Node(package="diffbot_control", executable="safety_filter", name="safety_filter",
             parameters=[params, sim_time], output="screen"),
        Node(package="rviz2", executable="rviz2", name="rviz2", parameters=[sim_time],
             arguments=["-d", PathJoinSubstitution([desc, "rviz", "diffbot.rviz"])],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
