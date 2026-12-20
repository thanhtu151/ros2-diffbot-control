cmake_minimum_required(VERSION 3.8)
project(diffbot_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake REQUIRED)
  # End-to-end: sim + follower + safety filter must reach the goal.
  add_launch_test(test/test_sim_lite_goal.py TIMEOUT 120)
endif()

ament_package()
