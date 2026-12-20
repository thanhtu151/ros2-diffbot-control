"""The xacro must expand to a valid URDF whose geometry matches the controller defaults."""
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
XACRO = os.path.join(HERE, "..", "urdf", "diffbot.urdf.xacro")


def expand(use_gazebo: bool) -> ET.Element:
    out = subprocess.run(
        ["xacro", XACRO, f"use_gazebo:={'true' if use_gazebo else 'false'}"],
        check=True, capture_output=True, text=True,
    ).stdout
    return ET.fromstring(out)


@pytest.mark.skipif(shutil.which("xacro") is None, reason="xacro not installed")
@pytest.mark.parametrize("use_gazebo", [False, True])
def test_xacro_expands(use_gazebo):
    root = expand(use_gazebo)
    links = {l.get("name") for l in root.findall("link")}
    assert {"base_footprint", "base_link", "left_wheel", "right_wheel", "laser_link", "imu_link"} <= links
    assert (root.find("gazebo") is not None) == use_gazebo


@pytest.mark.skipif(shutil.which("xacro") is None, reason="xacro not installed")
def test_geometry_matches_controller_defaults():
    root = expand(False)
    joints = {j.get("name"): j for j in root.findall("joint")}
    y_left = float(joints["left_wheel_joint"].find("origin").get("xyz").split()[1])
    y_right = float(joints["right_wheel_joint"].find("origin").get("xyz").split()[1])
    assert y_left - y_right == pytest.approx(0.30)  # wheel_separation in demo.yaml
    lidar_x = float(joints["laser_joint"].find("origin").get("xyz").split()[0])
    assert lidar_x == pytest.approx(0.10)  # lidar_offset_x in sim_node


@pytest.mark.skipif(shutil.which("check_urdf") is None or shutil.which("xacro") is None, reason="urdfdom tools missing")
def test_check_urdf(tmp_path):
    urdf = tmp_path / "diffbot.urdf"
    urdf.write_text(subprocess.run(["xacro", XACRO], check=True, capture_output=True, text=True).stdout)
    subprocess.run(["check_urdf", str(urdf)], check=True, capture_output=True)
