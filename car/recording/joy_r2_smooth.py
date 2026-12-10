#!/usr/bin/env python3
"""
joy_r2_smooth.py - SMOOTH joystick driving for the R2 (replaces yahboom_joy_R2 when collecting data).

Compared to the Yahboom joystick node:
  - Steering: linear.y = steering angle/1000 (degrees: 0.045 = 45 deg). Full stick = steer_max.
  - Small deadzone (5%) with NO jump: just past the deadzone the steering angle starts from 0.
  - Expo curve: low sensitivity near center (easy fine corrections), strong steering at full stick.
  - Rate limits on steering (steer_rate) and acceleration/deceleration (accel) -> no jerks.
  - Publishes steadily at 20 Hz.
Buttons: R2 (9) toggles driving on/off (like Yahboom). Select/L2 are left free for data_recorder.

Run (stop yahboom_joy first, keep joy_node running):
    pkill -f yahboom_joy
    python3 /root/temp/joy_r2_smooth.py
    python3 /root/temp/joy_r2_smooth.py --ros-args -p v_max:=0.5 -p steer_max:=0.045 -p expo:=0.5
"""
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy


class JoySmooth(Node):
    def __init__(self):
        super().__init__('joy_r2_smooth')
        p = self.declare_parameter
        p('v_max', 0.5)            # m/s at full throttle stick
        p('steer_max', 0.045)      # linear.y at full steering stick (0.045 = 45 deg)
        p('axis_speed', 1)
        p('axis_steer', 2)
        p('invert_steer', False)
        p('deadzone', 0.05)
        p('expo', 0.5)             # STEERING: 0 = linear, 1 = fully cubic
        p('expo_speed', 0.0)       # THROTTLE: linear (R2 motor won't turn below ~0.2 m/s)
        p('steer_rate', 0.15)      # linear.y units / s (0.15 -> 0..45 deg in 0.3 s)
        p('accel', 1.0)            # m/s^2
        p('enable_button', 9)      # R2
        p('rate', 20.0)
        g = lambda n: self.get_parameter(n).value
        self.g = g
        self.enabled = False
        self.prev_btn = 0
        self.ax = (0.0, 0.0)
        self.joy_time = 0.0
        self.v = 0.0
        self.s = 0.0
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Joy, 'joy', self.on_joy, 10)
        self.dt = 1.0 / g('rate')
        self.create_timer(self.dt, self.step)
        self.last_log = 0.0
        self.get_logger().info(f'Ready. Press R2 (button {g("enable_button")}) to ENABLE driving. '
                               f'v_max={g("v_max")} steer_max={g("steer_max")} expo={g("expo")}')

    def shape(self, x, e=None):
        dz = self.g('deadzone')
        if abs(x) <= dz:
            return 0.0
        y = (abs(x) - dz) / (1.0 - dz)                 # 0..1, no jump at the deadzone edge
        e = self.g('expo') if e is None else e
        y = (1 - e) * y + e * y ** 3
        return y if x > 0 else -y

    def on_joy(self, m):
        b = self.g('enable_button')
        if 0 <= b < len(m.buttons):
            if m.buttons[b] == 1 and self.prev_btn == 0:
                self.enabled = not self.enabled
                self.get_logger().info('>>> DRIVING: ON' if self.enabled else '<<< DRIVING: OFF')
                if not self.enabled:
                    self.v = self.s = 0.0
                    for _ in range(3):
                        self.pub.publish(Twist())
            self.prev_btn = m.buttons[b]
        a_v, a_s = self.g('axis_speed'), self.g('axis_steer')
        if max(a_v, a_s) < len(m.axes):
            st = m.axes[a_s] * (-1 if self.g('invert_steer') else 1)
            self.ax = (m.axes[a_v], st)
            self.joy_time = time.monotonic()

    def step(self):
        if not self.enabled:
            return
        if time.monotonic() - self.joy_time > 0.5:      # joystick lost -> stop
            self.ax = (0.0, 0.0)
        v_t = self.shape(self.ax[0], self.g('expo_speed')) * self.g('v_max')
        s_t = self.shape(self.ax[1]) * self.g('steer_max')
        dv = self.g('accel') * self.dt
        ds = self.g('steer_rate') * self.dt
        self.v += max(-dv, min(dv, v_t - self.v))
        self.s += max(-ds, min(ds, s_t - self.s))
        t = Twist()
        t.linear.x, t.linear.y = self.v, self.s
        self.pub.publish(t)
        now = time.monotonic()
        if now - self.last_log > 1.0 and (abs(self.v) > 1e-3 or abs(self.s) > 1e-4):
            self.get_logger().info(f'v={self.v:+.2f} m/s  steer={self.s * 1000:+.0f} deg')
            self.last_log = now


def main():
    rclpy.init()
    n = JoySmooth()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.pub.publish(Twist())
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()