cmake_minimum_required(VERSION 3.0.2)
project(pguard_anomaly_detection)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  nav_msgs
  geometry_msgs
  message_generation
)

add_message_files(
  FILES
  AnomalyAlert.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs sensor_msgs nav_msgs message_runtime
)
