#!/bin/bash
# start_ekf_imu.sh - Replace Yahboom's EKF with an IMU-based EKF (run AFTER bringup / mapping launch is running)
# Usage: bash /root/temp/ekf/start_ekf_imu.sh
DIR=/root/temp/ekf
echo ">> Stopping old EKF and old imu_flip (if any)"
pkill -f "robot_localization/ekf_node"
pkill -f "imu_flip.py"
sleep 1
echo ">> Starting imu_flip.py"
nohup python3 $DIR/imu_flip.py > $DIR/imu_flip.log 2>&1 &
echo ">> Starting new EKF with $DIR/ekf_r2_imu.yaml"
nohup ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_filter_node \
      --params-file $DIR/ekf_r2_imu.yaml -r odometry/filtered:=odom > $DIR/ekf_imu.log 2>&1 &
sleep 3
echo ">> Check:"
ros2 node list --no-daemon | grep -E "ekf|imu_flip"
echo ">> Logs: $DIR/ekf_imu.log  and  $DIR/imu_flip.log"
