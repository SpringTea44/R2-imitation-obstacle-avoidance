#!/usr/bin/env python3
"""
drive_dist.py - Make the car drive straight BY ITSELF for a distance (default 1.5 m by odom), then STOP,
and print the distance + angle measured by odom to compare against a tape measure.

Needs: bringup running (TF odom -> base_footprint available), joy_ctrl STOPPED (pkill -f yahboom_joy).
Run (inside the container):
    python3 /root/temp/drive_dist.py                 # 1.5 m, 0.2 m/s
    python3 /root/temp/drive_dist.py 2.0 0.3         # 2.0 m, 0.3 m/s
Safety: stops automatically at the max time (3 x expected time) or on Ctrl+C.
"""
import math
import sys
import threading
import time

import rclpy
import rclpy.executors
from rclpy.node import Node
from geometry_msgs.msg import Twist
import tf2_ros


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class DriveDist(Node):
    def __init__(self, dist, speed):
        super().__init__('drive_dist')
        self.dist, self.speed = dist, speed
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

    def pose(self):
        t = self.tf_buf.lookup_transform('odom', 'base_footprint', rclpy.time.Time())
        return (t.transform.translation.x, t.transform.translation.y,
                yaw_from_quat(t.transform.rotation))

    def send(self, v):
        m = Twist()
        m.linear.x = float(v)
        self.pub.publish(m)


def main():
    dist = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    rclpy.init()
    n = DriveDist(dist, speed)
    # Process callbacks (TF) CONTINUOUSLY in a separate thread -> TF always fresh, no lag
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()

    # wait for TF to be ready
    t_end = time.time() + 5.0
    start = None
    while time.time() < t_end and start is None:
        time.sleep(0.1)
        try:
            start = n.pose()
        except Exception:
            pass
    if start is None:
        print('No TF odom -> base_footprint. Is bringup running?')
        print('  -> In another terminal: ros2 launch yahboomcar_bringup yahboomcar_bringup_R2_launch.py')
        ex.shutdown()
        n.destroy_node()
        rclpy.shutdown()
        return
    x0, y0, yaw0 = start
    print(f'Starting: driving {dist} m at {speed} m/s ...')

    max_time = 3.0 * dist / speed
    t0 = time.time()
    d = 0.0
    try:
        while time.time() - t0 < max_time:
            x, y, _ = n.pose()
            d = math.hypot(x - x0, y - y0)
            if d >= dist:
                break
            n.send(speed)
            print(f'\r  odom: {d:5.3f} m', end='', flush=True)
            time.sleep(0.05)
        else:
            print('\nMAX TIME REACHED -> stopping (is the car moving?)')
    except KeyboardInterrupt:
        print('\nCtrl+C')
    finally:
        for _ in range(5):                       # send stop a few times to be safe
            n.send(0.0)
            time.sleep(0.05)

    # wait for the car to fully stop, then read odom one last time
    time.sleep(1.5)
    x, y, yaw = n.pose()
    d = math.hypot(x - x0, y - y0)
    dyaw = math.degrees((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
    print('\n===== RESULT (odom) =====')
    print(f'Odom distance    : {d:.3f} m   (includes coasting while braking)')
    print(f'Odom heading err : {dyaw:+.1f} deg  (+ = left, - = right)')
    print('Measure the real distance D with a tape, then compute  k = D / odom_distance')
    ex.shutdown()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()