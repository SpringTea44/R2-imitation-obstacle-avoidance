#!/usr/bin/env python3
"""
joy_teleop.py - Drive the ROSMASTER R2 with a USB gamepad: /joy -> /cmd_vel

Run first (inside the container):
    ros2 run joy joy_node            # reads gamepad /dev/input/js0 -> topic /joy
Then:
    python3 /root/temp/joy_teleop.py
    python3 /root/temp/joy_teleop.py --ros-args -p axis_linear:=1 -p axis_angular:=2 -p deadman_button:=4

How to drive:
    - HOLD the deadman button (default LB = 4) + left stick up/down -> forward/reverse
                                              + right stick left/right -> turn
    - Also hold the turbo button (default RB = 5) -> max speed
    - Release deadman -> car STOPS and the node goes SILENT (publishes nothing) -> no /cmd_vel
      conflict with policy_node.py when driving autonomously.
Axis / button numbers vary by gamepad: check with  ros2 topic echo /joy
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy


class JoyTeleop(Node):
    def __init__(self):
        super().__init__('joy_teleop')
        p = self.declare_parameter
        p('axis_linear', 1)          # left stick, vertical
        p('axis_angular', 3)         # right stick, horizontal
        p('deadman_button', 4)       # LB; -1 = no need to hold a button (NOT recommended)
        p('turbo_button', 5)         # RB
        p('v_normal', 0.2)           # m/s
        p('v_turbo', 0.4)
        p('w_normal', 1.0)           # rad/s
        p('w_turbo', 1.5)
        p('deadzone', 0.1)           # ignore small stick jitter
        p('invert_angular', False)   # invert turning if the gamepad is reversed
        p('rate', 20.0)
        g = lambda n: self.get_parameter(n).value
        self.cfg = {n: g(n) for n in ['axis_linear', 'axis_angular', 'deadman_button', 'turbo_button',
                                       'v_normal', 'v_turbo', 'w_normal', 'w_turbo', 'deadzone',
                                       'invert_angular']}
        self.joy = None
        self.active = False
        self.stop_count = 0
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Joy, '/joy', self.on_joy, 10)
        self.create_timer(1.0 / g('rate'), self.step)
        self.get_logger().info(f'Ready. Hold button {self.cfg["deadman_button"]} + push the sticks to drive.')

    def on_joy(self, msg):
        self.joy = msg

    @staticmethod
    def get(arr, i, default=0.0):
        return arr[i] if 0 <= i < len(arr) else default

    def step(self):
        c = self.cfg
        if self.joy is None:
            return
        held = c['deadman_button'] < 0 or self.get(self.joy.buttons, c['deadman_button'], 0) == 1
        if not held:
            # button just released: send stop 3 times to be safe, then go silent
            if self.active or self.stop_count > 0:
                if self.active:
                    self.stop_count, self.active = 3, False
                    self.get_logger().info('Deadman released -> STOP')
                self.send(0.0, 0.0)
                self.stop_count -= 1
            return
        if not self.active:
            self.get_logger().info('Deadman -> MANUAL DRIVING')
        self.active, self.stop_count = True, 0
        turbo = self.get(self.joy.buttons, c['turbo_button'], 0) == 1
        a_lin = self.get(self.joy.axes, c['axis_linear'])
        a_ang = self.get(self.joy.axes, c['axis_angular'])
        a_lin = 0.0 if abs(a_lin) < c['deadzone'] else a_lin
        a_ang = 0.0 if abs(a_ang) < c['deadzone'] else a_ang
        if c['invert_angular']:
            a_ang = -a_ang
        v = a_lin * (c['v_turbo'] if turbo else c['v_normal'])
        w = a_ang * (c['w_turbo'] if turbo else c['w_normal'])
        self.send(v, w)

    def send(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub.publish(m)


def main():
    rclpy.init()
    node = JoyTeleop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.send(0.0, 0.0)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()