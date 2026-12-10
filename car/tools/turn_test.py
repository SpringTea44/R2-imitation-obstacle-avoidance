#!/usr/bin/env python3
"""
turn_test.py - The car drives in a circle BY ITSELF and STOPS when the IMU reports the target angle (default 360 deg)
(IMU angle is converted to the CAR frame via TF -> turning LEFT is always POSITIVE, per ROS convention),
then compares the turned angle from: IMU (close to reality) / odom after EKF (TF) / wheel odom (/odom_raw).

Needs: bringup running, joy_ctrl STOPPED (pkill -f yahboom_joy), ~2 x 2 m of free space.
Run (inside the container):
    python3 /root/temp/turn_test.py              # turn LEFT 360 deg
    python3 /root/temp/turn_test.py -360         # turn RIGHT 360 deg
    python3 /root/temp/turn_test.py 360 0.2 1.0  # angle, forward speed (m/s), turn command (rad/s)
    python3 /root/temp/turn_test.py 360 0.2 1.0 /imu/data_flipped   # use the sign-corrected IMU
Safety: stops automatically after 60 s or on Ctrl+C.
"""
import math
import sys
import threading
import time

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
import tf2_ros


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Unwrap:
    """Accumulates angle without jumping at +/-180."""
    def __init__(self):
        self.prev, self.total = None, 0.0

    def add(self, yaw):
        if self.prev is not None:
            self.total += wrap(yaw - self.prev)
        self.prev = yaw


class TurnTest(Node):
    def __init__(self, imu_topic='/imu/data'):
        super().__init__('turn_test')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.lock = threading.Lock()
        self.gz, self.t_imu = [], None
        self.imu_angle, self.bias, self.measuring = 0.0, 0.0, False
        self.raw = Unwrap()
        self.r_z, self.imu_frame = None, ''
        self.raw_seen = False
        self.create_subscription(Imu, imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom_raw', self.on_raw, 20)
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

    def on_imu(self, m):
        now = time.monotonic()
        if self.r_z is None:                      # get the IMU mounting orientation from TF (once)
            try:
                t = self.tf_buf.lookup_transform('base_footprint', m.header.frame_id, rclpy.time.Time())
                q = t.transform.rotation
                # 3rd row of rotation matrix R (base <- imu): z_base = R20*wx + R21*wy + R22*wz
                self.r_z = (2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x),
                            1 - 2 * (q.x * q.x + q.y * q.y))
                self.imu_frame = m.header.frame_id
            except Exception:
                return
        a = m.angular_velocity
        z = self.r_z[0] * a.x + self.r_z[1] * a.y + self.r_z[2] * a.z   # yaw rate about the CAR's z axis
        with self.lock:
            if self.measuring and self.t_imu is not None:
                self.imu_angle += (z - self.bias) * (now - self.t_imu)
            elif not self.measuring:
                self.gz.append(z)
            self.t_imu = now

    def on_raw(self, m):
        self.raw_seen = True
        if self.measuring:
            self.raw.add(yaw_from_quat(m.pose.pose.orientation))

    def tf_yaw(self):
        t = self.tf_buf.lookup_transform('odom', 'base_footprint', rclpy.time.Time())
        return yaw_from_quat(t.transform.rotation)

    def send(self, v, w):
        self.last_cmd = (v, w)
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub.publish(m)


def main():
    target = float(sys.argv[1]) if len(sys.argv) > 1 else 360.0
    v = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    w = abs(float(sys.argv[3])) if len(sys.argv) > 3 else 1.0
    w = math.copysign(w, target)
    imu_topic = sys.argv[4] if len(sys.argv) > 4 else '/imu/data'
    rclpy.init()
    n = TurnTest(imu_topic)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    print('Measuring IMU bias while stationary (2 s) - do NOT touch the car ...')
    time.sleep(2.0)
    with n.lock:
        if not n.gz:
            print(f'No data on {imu_topic}. Are bringup / imu_flip.py running?')
            ex.shutdown(); n.destroy_node(); rclpy.shutdown(); return
        n.bias = sum(n.gz) / len(n.gz)
    try:
        ekf = Unwrap()
        ekf.add(n.tf_yaw())
    except Exception as e:
        print('No TF odom -> base_footprint:', e)
        ex.shutdown(); n.destroy_node(); rclpy.shutdown(); return

    print(f'IMU frame = {n.imu_frame}, IMU z axis in car frame = ({n.r_z[0]:+.2f}, {n.r_z[1]:+.2f}, {n.r_z[2]:+.2f})')
    print(f'IMU bias = {n.bias:+.4f} rad/s. Starting to turn {"LEFT" if target > 0 else "RIGHT"} '
          f'until the IMU reports {target:+.0f} deg (v={v}, w={w:+.2f}) ...')
    with n.lock:
        n.imu_angle, n.measuring = 0.0, True
    t0 = time.time()
    try:
        while time.time() - t0 < 60.0:
            with n.lock:
                a = math.degrees(n.imu_angle)
            if abs(a) >= abs(target):
                break
            ekf.add(n.tf_yaw())
            n.send(v, w)
            print(f'\r  IMU: {a:+7.1f} deg | odom (EKF): {math.degrees(ekf.total):+7.1f} deg   ',
                  end='', flush=True)
            time.sleep(0.05)
        else:
            print('\n60 s ELAPSED -> stopping')
    except KeyboardInterrupt:
        print('\nCtrl+C')
    finally:
        for _ in range(5):
            n.send(0.0, 0.0)
            time.sleep(0.05)

    t_end = time.time() + 1.0            # wait for the car to fully stop, keep tracking the angle
    while time.time() < t_end:
        ekf.add(n.tf_yaw())
        time.sleep(0.05)
    with n.lock:
        n.measuring = False
        imu = math.degrees(n.imu_angle)
    e = math.degrees(ekf.total)
    r = math.degrees(n.raw.total)
    print('\n===== RESULT =====')
    print(f'IMU (near reality)    : {imu:+8.1f} deg')
    print(f'Odom after EKF (TF)   : {e:+8.1f} deg  ratio = {e / imu if imu else float("nan"):.2f}')
    if n.raw_seen:
        print(f'Wheel odom /odom_raw : {r:+8.1f} deg  ratio = {r / imu if imu else float("nan"):.2f}')
    print('Ratio ~1.00 = correct. Check visually: did the car body turn exactly 1 full turn?')
    ex.shutdown()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()