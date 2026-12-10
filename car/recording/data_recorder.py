#!/usr/bin/env python3
"""
data_recorder.py - Collect training data "drive in a known map + avoid obstacles" for the ROSMASTER R2

Records each step (default 10 Hz):
    - lidar scan reduced to N beams (default 360 = 1 deg/beam) -> input
    - cmd_vel drive command (v, w) from the joystick          -> label (human action)
    - robot pose in the map (x, y, yaw) via TF map->base      -> context / goal
    - measured velocity from odom (v, w)
    - CAMERA (use_camera:=true): 80x60 depth image (mm, uint16) + 128x96 color image + intrinsics K
      -> train.py --camera computes "obstacles per image column" (sees objects lower than the lidar)

Joystick buttons:
    record_button (10 = Select): start recording / stop + save episode
    discard_button (8 = L2)   : recording -> discard current episode; idle -> delete last saved one (to dataset/trash/)
Each stop = 1 episode -> saved as:
    /root/temp/dataset/ep_YYYYmmdd_HHMMSS.npz   (numpy arrays, load directly into PyTorch/TF)
    /root/temp/dataset/ep_YYYYmmdd_HHMMSS.csv   (summary, open in Excel)

Run (inside the container, with chassis + lidar + map localization + joystick running):
    python3 /root/temp/data_recorder.py
    python3 /root/temp/data_recorder.py --ros-args -p record_button:=7 -p base_frame:=base_footprint
Ctrl+C: save the episode being recorded (if any), then exit.
"""
import csv
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Joy, LaserScan
import tf2_ros

import sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), '/root/temp/training']
from policy_common import image_to_array, scale_K, shrink_color, shrink_depth


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def reduce_scan(msg, n_beams):
    """Bin a scan (any number of beams) into n_beams equal angular bins over -180..180 deg.
    Each bin takes the SMALLEST range (safe for obstacle avoidance).
    Bins with no valid point -> range_max (treated as free)."""
    out = np.full(n_beams, msg.range_max, dtype=np.float32)
    width = 2 * math.pi / n_beams
    for i, r in enumerate(msg.ranges):
        if math.isinf(r) or math.isnan(r) or not (msg.range_min <= r <= msg.range_max):
            continue
        th = msg.angle_min + i * msg.angle_increment
        k = int(((th + math.pi) % (2 * math.pi)) / width) % n_beams
        if r < out[k]:
            out[k] = r
    return out


class DataRecorder(Node):
    def __init__(self):
        super().__init__('data_recorder')
        p = self.declare_parameter
        p('rate', 10.0)                 # recording rate (Hz)
        p('n_beams', 360)               # number of beams after reduction
        p('scan_topic', '/scan')
        p('cmd_topic', '/cmd_vel')
        p('odom_topic', '/odom')
        p('joy_topic', '/joy')
        p('map_frame', 'map')
        p('base_frame', 'base_link')
        p('record_button', 10)          # START / STOP + SAVE button; -1 = record from the start, no joystick needed
        p('discard_button', 8)          # DELETE button: recording -> discard current episode; idle -> delete last saved
        p('min_steps', 30)              # shorter episodes (3 s) -> not saved
        p('max_nan_frac', 0.2)          # >20% of steps without a pose (AMCL) -> warning
        p('steer_field', 'linear.y')    # R2: Yahboom joystick sends STEERING in linear.y (not angular.z)
        p('skip_idle', True)            # skip steps where the robot is stationary (v=w=0)
        p('out_dir', '/root/temp/dataset')
        p('use_camera', False)          # true = also record the depth camera (+ color)
        p('depth_topic', '/camera/depth/image_raw')
        p('color_topic', '/camera/color/image_raw')
        p('info_topic', '/camera/depth/camera_info')
        p('save_color', True)           # also record 128x96 color images (for train.py --image)
        p('color_w', 128)
        p('color_h', 96)
        g = lambda n: self.get_parameter(n).value
        self.n_beams = g('n_beams')
        self.map_frame, self.base_frame = g('map_frame'), g('base_frame')
        self.btn = g('record_button')
        self.del_btn = g('discard_button')
        self.min_steps = g('min_steps')
        self.max_nan = g('max_nan_frac')
        self.prev_del = 0
        self.last_saved = None          # name of the last saved episode (for delete button)
        self.skip_idle = g('skip_idle')
        self.out_dir = g('out_dir')
        os.makedirs(self.out_dir, exist_ok=True)

        self.scan = None
        self.cmd = (0.0, 0.0)
        self.cmd_time = 0.0
        self.odom_v = (0.0, 0.0)
        self.prev_btn = 0
        self.recording = self.btn < 0
        self.buf = []
        self.warned_tf = False
        self.use_cam = bool(g('use_camera'))
        self.depth, self.depth_time, self.color, self.camK = None, 0.0, None, None
        self.color_time = 0.0
        self.save_color = bool(g('save_color'))
        self.color_wh = (int(g('color_w')), int(g('color_h')))

        self.create_subscription(LaserScan, g('scan_topic'), self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Twist, g('cmd_topic'), self.on_cmd, 10)
        self.create_subscription(Odometry, g('odom_topic'), self.on_odom, 10)
        self.create_subscription(Joy, g('joy_topic'), self.on_joy, 10)
        if self.use_cam:
            self.create_subscription(Image, g('depth_topic'), self.on_depth, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, g('info_topic'), self.on_info, qos_profile_sensor_data)
            if self.save_color:
                self.create_subscription(Image, g('color_topic'), self.on_color, qos_profile_sensor_data)
            self.get_logger().info(f'CAMERA: {g("depth_topic")} + {g("info_topic")}'
                                   + (f' + {g("color_topic")}' if self.save_color else ''))
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.create_timer(1.0 / g('rate'), self.step)

        msg = 'RECORDING' if self.recording else f'Button {self.btn} = START / STOP+SAVE'
        msg += f' | button {self.del_btn} = DELETE (discard current / delete last saved episode)'
        self.get_logger().info(f'Ready. {msg}. Saving to {self.out_dir}')

    # ---------- callbacks ----------
    def on_scan(self, msg):
        self.scan = msg

    def on_depth(self, msg):
        try:
            d = image_to_array(msg)
        except ValueError as e:
            return self.why(str(e))
        self.depth = (np.round(shrink_depth(d) * 1000.0)).astype(np.uint16)       # mm
        self.depth_size = (msg.width, msg.height)
        self.depth_time = time.monotonic()

    def on_color(self, msg):
        try:
            self.color = shrink_color(image_to_array(msg), *self.color_wh)
            self.color_time = time.monotonic()
        except ValueError:
            pass

    def on_info(self, msg):
        if self.camK is None:
            self.camK = scale_K(list(msg.k), msg.width, msg.height)
            self.get_logger().info(f'CAMERA K (80x60 image): fx={self.camK[0]:.1f} fy={self.camK[1]:.1f} '
                                   f'cx={self.camK[2]:.1f} cy={self.camK[3]:.1f}')

    def on_cmd(self, msg):
        part, axis = self.get_parameter('steer_field').value.split('.')
        self.cmd = (msg.linear.x, getattr(getattr(msg, part), axis))
        self.cmd_time = time.monotonic()

    def on_odom(self, msg):
        self.odom_v = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def on_joy(self, msg):
        if 0 <= self.del_btn < len(msg.buttons):
            d = msg.buttons[self.del_btn]
            if d == 1 and self.prev_del == 0:
                self.discard()
            self.prev_del = d
        if self.btn < 0 or self.btn >= len(msg.buttons):
            return
        b = msg.buttons[self.btn]
        if b == 1 and self.prev_btn == 0:          # rising edge -> toggle state
            if self.recording:
                self.recording = False
                self.save_episode()
            else:
                self.recording = True
                self.buf = []
                self.get_logger().info('>>> START RECORDING new episode')
        self.prev_btn = b

    def discard(self):
        if self.recording:
            n = len(self.buf)
            self.buf = []
            if self.btn >= 0:
                self.recording = False
                self.get_logger().warn(f'XXX DISCARDED current episode ({n} steps). Press {self.btn} to record again')
            else:
                self.get_logger().warn(f'XXX DISCARDED {n} recorded steps, recording anew')
            return
        if self.last_saved is None:
            self.get_logger().info('No recently saved episode to delete')
            return
        trash = os.path.join(self.out_dir, 'trash')
        os.makedirs(trash, exist_ok=True)
        for ext in ('.npz', '.csv'):
            src = os.path.join(self.out_dir, self.last_saved + ext)
            if os.path.exists(src):
                os.replace(src, os.path.join(trash, self.last_saved + ext))
        self.get_logger().warn(f'XXX DELETED {self.last_saved} (moved to dataset/trash/)')
        self.last_saved = None

    # ---------- get robot pose in the map ----------
    def get_pose(self):
        try:
            t = self.tf_buf.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
            tr = t.transform.translation
            return (tr.x, tr.y, yaw_from_quat(t.transform.rotation))
        except Exception as e:
            if not self.warned_tf:
                self.get_logger().warn(f'No TF {self.map_frame}->{self.base_frame} yet '
                                       f'(is map localization running?): {e}. Recorded pose = NaN')
                self.warned_tf = True
            return (math.nan, math.nan, math.nan)

    # ---------- each step ----------
    def why(self, s):
        """Recording but no step could be recorded -> report why (at most once / 2 s)."""
        now = time.monotonic()
        if now - getattr(self, 'last_why', 0.0) > 2.0:
            self.get_logger().warn(f'Recording but SKIPPING step: {s}')
            self.last_why = now

    def step(self):
        if not self.recording:
            return
        if self.scan is None:
            return self.why('no /scan received yet (lidar not running?)')
        # cmd_vel older than 0.5 s -> assume the driver let go (v=w=0)
        if self.cmd_time == 0.0:
            return self.why('no /cmd_vel received yet (yahboom_joy not running?)')
        v, w = self.cmd if time.monotonic() - self.cmd_time < 0.5 else (0.0, 0.0)
        if self.skip_idle and abs(v) < 1e-3 and abs(w) < 1e-3:
            return self.why(f'/cmd_vel = 0 (stick idle / no R2?) last cmd: v={self.cmd[0]:.2f} w={self.cmd[1]:.2f}')
        if self.use_cam:
            if self.depth is None or time.monotonic() - self.depth_time > 0.5:
                return self.why('no / lost camera depth image (camera driver running? right topic?)')
            if self.camK is None:
                return self.why('no camera_info received yet (info_topic)')
            if self.save_color and (self.color is None or time.monotonic() - self.color_time > 0.5):
                return self.why('no / lost camera COLOR image (color_topic)')
        self.buf.append({
            'depth': self.depth if self.use_cam else None,
            'color': self.color if (self.use_cam and self.save_color) else None,
            't': time.time(),
            'scan': reduce_scan(self.scan, self.n_beams),
            'pose': self.get_pose(),
            'cmd': (v, w),
            'odom': self.odom_v,
        })
        if len(self.buf) % 50 == 0:
            self.get_logger().info(f'Recorded {len(self.buf)} steps')

    # ---------- save files ----------
    def save_episode(self):
        n = len(self.buf)
        if n < self.min_steps:
            self.get_logger().warn(f'<<< Stopped: episode too short ({n} < {self.min_steps} steps), NOT saved')
            self.buf = []
            return
        name = time.strftime('ep_%Y%m%d_%H%M%S')
        t = np.array([b['t'] for b in self.buf], dtype=np.float64)
        scan = np.stack([b['scan'] for b in self.buf])                       # (N, n_beams)
        pose = np.array([b['pose'] for b in self.buf], dtype=np.float32)     # (N, 3) x,y,yaw
        cmd = np.array([b['cmd'] for b in self.buf], dtype=np.float32)       # (N, 2) v,w
        odom = np.array([b['odom'] for b in self.buf], dtype=np.float32)     # (N, 2) v,w
        angles = np.linspace(-180, 180, self.n_beams, endpoint=False) + 180.0 / self.n_beams
        extra = {}
        if self.use_cam:
            extra['depth'] = np.stack([b['depth'] for b in self.buf])                 # (N, 60, 80) mm
            extra['cam_K'] = self.camK                                                # fx, fy, cx, cy (80x60)
            cols = [b['color'] for b in self.buf]
            if self.save_color and all(c is not None for c in cols):
                extra['color'] = np.stack(cols)                                       # (N, 96, 128, 3)
        np.savez_compressed(os.path.join(self.out_dir, name + '.npz'),
                            t=t, scan=scan, pose=pose, cmd=cmd, odom=odom, angles_deg=angles,
                            steer_field=self.get_parameter('steer_field').value, **extra)

        def sector_min(row, lo, hi):                 # minimum range within [lo, hi] deg (lidar angles)
            a2 = np.where(angles < lo, angles + 360, angles)
            m = (a2 >= lo) & (a2 <= hi)
            return float(row[m].min())

        with open(os.path.join(self.out_dir, name + '.csv'), 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['t', 'x', 'y', 'yaw', 'v_cmd', 'w_cmd', 'v_odom', 'w_odom',
                         'min_front', 'min_left', 'min_right'])
            for i in range(n):
                wr.writerow([f'{t[i]:.3f}', *[f'{a:.3f}' for a in pose[i]],
                             *[f'{a:.3f}' for a in cmd[i]], *[f'{a:.3f}' for a in odom[i]],
                             f'{sector_min(scan[i], 150, 210):.3f}',      # lidar rotated 180 deg: car front = 180
                             f'{sector_min(scan[i], -120, -60):.3f}',     # car left = lidar -90
                             f'{sector_min(scan[i], 60, 120):.3f}'])      # car right = lidar +90
        nan_frac = float(np.isnan(pose).any(axis=1).mean())
        self.last_saved = name
        self.n_saved = getattr(self, 'n_saved', 0) + 1
        self.get_logger().info(f'<<< Saved {name}: {n} steps, {t[-1] - t[0]:.0f} s, '
                               f'v_avg {np.abs(cmd[:, 0]).mean():.2f} m/s, '
                               f'nearest ahead {np.concatenate([scan[:, :10], scan[:, -10:]], 1).min():.2f} m'
                               + (f', camera {len(extra["depth"])} images' if self.use_cam else '') + ' | '
                               + f'session total {self.n_saved} episodes')
        if nan_frac > self.max_nan:
            self.get_logger().warn(f'!!! {nan_frac * 100:.0f}% of steps have NO pose (AMCL) -> '
                                   f'consider DELETING (button {self.del_btn}) and check localization')
        self.buf = []


def main():
    rclpy.init()
    node = DataRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if node.recording:
        node.save_episode()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
