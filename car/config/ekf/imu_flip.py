#!/usr/bin/env python3
"""
imu_flip.py - Fix the SIGN of the IMU yaw rate on the R2 (IMU reports left turns as negative, against ROS convention).

/imu/data  -->  negate angular_velocity.z (and x, y if wanted)  -->  /imu/data_flipped
The new EKF (ekf_r2_imu.yaml) reads /imu/data_flipped.

Run (inside the container):  python3 /root/temp/ekf/imu_flip.py
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

GYRO_Z_VAR = 0.0004     # z yaw-rate variance (~0.02 rad/s), used when the IMU sends covariance = 0


class ImuFlip(Node):
    def __init__(self):
        super().__init__('imu_flip')
        # RELIABLE (depth 10): compatible with both the EKF (reliable) and turn_test (best effort)
        self.pub = self.create_publisher(Imu, '/imu/data_flipped', 10)
        self.create_subscription(Imu, '/imu/data', self.cb, qos_profile_sensor_data)
        self.n = 0
        self.get_logger().info('/imu/data -> negate z -> /imu/data_flipped')

    def cb(self, m):
        m.angular_velocity.z = -m.angular_velocity.z
        cov = list(m.angular_velocity_covariance)
        if cov[8] <= 0.0:
            cov[8] = GYRO_Z_VAR
            m.angular_velocity_covariance = cov
        self.pub.publish(m)
        self.n += 1


def main():
    rclpy.init()
    n = ImuFlip()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()