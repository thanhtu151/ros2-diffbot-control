from glob import glob

from setuptools import find_packages, setup

package_name = "diffbot_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nguyen Thanh Tu",
    maintainer_email="thanhtu151@users.noreply.github.com",
    description="Differential-drive robot control stack (PID, odometry, pure pursuit, safety filter)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "diffbot_sim = diffbot_control.sim_node:main",
            "path_follower = diffbot_control.path_follower_node:main",
            "safety_filter = diffbot_control.safety_filter_node:main",
            "ga_tune = diffbot_control.ga_tune_cli:main",
        ],
    },
)
