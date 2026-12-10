#!/usr/bin/env python3
"""
steer_test.py - Measure steering command /cmd_vel linear.y -> REAL steering angle (reads /vel_raw linear.y = deg).
LIFT THE CAR (wheels off the ground). Stop yahboom_joy first: pkill -f yahboom_joy

    python3 /root/temp/steer_test.py            # vx = 0
    python3 /root/temp/steer_test.py 0.3        # vx = 0.3 m/s (rear wheels spin)

Prints a table: cmd y | steering angle (deg) | reported speeds. Sends a 0 command at the end.
"""
import sys
import threading
import time

import rclpy
from geometry_msgs.msg import Twist

# R2 firmware: linear.y = STEERING ANGLE (deg) / 1000  -> 45 deg = 0.045
VALUES = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06,
          -0.01, -0.02, -0.03, -0.045]


def main():
    vx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    global VALUES
    if len(sys.argv) > 2:                       # custom levels: steer_test.py 0.3 0.01 0.02 ...
        VALUES = [float(v) for v in sys.argv[2:]]
    rclpy.init()
    node = rclpy.create_node('steer_test')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)
    fb = {'y': float('nan'), 'z': float('nan'), 'x': float('nan')}

    def on_vel(m):
        fb['x'], fb['y'], fb['z'] = m.linear.x, m.linear.y, m.angular.z
    node.create_subscription(Twist, '/vel_raw', on_vel, 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    time.sleep(1.0)
    print(f'vx = {vx} m/s')
    print(f'{"cmd y":>8} | {"steer (deg)":>12} | {"vx report":>9} | {"angular report":>14}')
    try:
        for y in VALUES:
            t = Twist()
            t.linear.x, t.linear.y = vx, y
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:
                pub.publish(t)
                time.sleep(0.1)
            print(f'{y:8.3f} | {fb["y"]:12.1f} | {fb["x"]:9.2f} | {fb["z"]:14.2f}')
    finally:
        for _ in range(10):
            pub.publish(Twist())
            time.sleep(0.1)
        print('Sent 0 command (wheels straight, stopped)')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()