"""Build a map with slam_toolbox while the robot follows its path.

    ros2 launch diffbot_bringup slam.launch.py            # lightweight sim
    ros2 launch diffbot_bringup slam.launch.py sim:=gazebo
Requires: sudo apt install ros-jazzy-slam-toolbox
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sim = LaunchConfiguration("sim")
    bringup = FindPackageShare("diffbot_bringup")
    is_gazebo = PythonExpression(["'", sim, "' == 'gazebo'"])
    is_lite = PythonExpression(["'", sim, "' != 'gazebo'"])
    return LaunchDescription([
        DeclareLaunchArgument("sim", default_value="lite", choices=["lite", "gazebo"]),
        DeclareLaunchArgument("rviz", default_value="true"),
        IncludeLaunchDescription(
            PathJoinSubstitution([bringup, "launch", "sim_lite.launch.py"]),
            launch_arguments={"rviz": LaunchConfiguration("rviz")}.items(),
            condition=IfCondition(is_lite),
        ),
        IncludeLaunchDescription(
            PathJoinSubstitution([bringup, "launch", "gazebo.launch.py"]),
            launch_arguments={"rviz": LaunchConfiguration("rviz")}.items(),
            condition=IfCondition(is_gazebo),
        ),
        Node(
            package="slam_toolbox",
            executable="async_slam_toolbox_node",
            name="slam_toolbox",
            output="screen",
            parameters=[PathJoinSubstitution([bringup, "config", "slam.yaml"]), {"use_sim_time": ParameterValue(is_gazebo, value_type=bool)}],
        ),
    ])
