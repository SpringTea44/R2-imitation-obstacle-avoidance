#!/usr/bin/env python3
"""
policy_node.py - Run the trained network on the ROBOT: lidar (+ goal) -> /cmd_vel
Needs only numpy (no PyTorch). Put in the same directory: policy_common.py, policy.npz

    python3 /root/temp/training/policy_node.py
    python3 /root/temp/training/policy_node.py --ros-args -p enable_button:=10 -p v_limit:=0.2

SAFETY:
  - OFF by default. Press enable_button on the gamepad to toggle self-driving on/off.
  - Safety layer: obstacle within +/-stop_half deg in front < stop_dist -> v = 0 (only reverse/stop allowed).
    Default +/-20 deg, 0.30 m (matches manual-driving data; the old +/-30 deg, 0.4 m blocked 17% of driven steps).
  - Also: BODY CORRIDOR (width 2*stop_halfw) along the path the car is about to take (per steer command) - a lidar
    point in the corridor closer than stop_dist -> also stop. Catches objects at the car's CORNER (e.g. -30 deg,
    0.18 m) that the +/-20 deg zone misses.
  - LOW OBJECT MEMORY (low_mem): objects the FLOOR COLOR camera sees but lidar does NOT (cans, low boxes) -> remember
    their position via odom for low_keep s and add them to the body corridor even after they leave the camera view
    (the camera only sees floor farther than ~0.34 m).
  - Blocked > block_time -> BACK UP (back_speed 0.2, steer reversed) -> ESCAPE (slow forward, steer toward open
    side) -> hand back to the network.
    ESCAPE is extended (up to escape_max s) while there is still an object < escape_clear m within +/-30 deg in
    front (not yet past it).
    Blocked again within escape_keep s of the previous one -> BACK UP/ESCAPE on the SAME side (no flip-flopping).
    ESCAPE does not always use full lock: each step tries 6 steer levels and picks the one with the longest clear
    body corridor (does not drive into the wall).
    At the start of ESCAPE compare both sides: other side clearly more open (>= 0.25 m) -> switch side.
  - BLACK BOX: pressing OFF (taking over) -> saves the last 3 s (lidar, image, commands, clearance on both sides)
    to hopden/tat_*.npz and prints a summary to the log. Send that file / log to see what the car was about to hit.
  - SAFETY logs show the SOURCE of the stop (lidar / depth / floor color), angle, side clearances, net steer.
  - Lidar lost > 0.5 s, color / depth image older than max_age (1.0 s) -> stop.
  - Error in the control loop -> stop the car, log the error, retry next step. Node exits for any reason -> send
    stop.
  - Gap > 0.5 s (sensor lost, error, just enabled) -> drop old action chunks (diffusion/act) and steer filter.
  - Every 50 steps: warn if compute is too slow for the cycle (rate).
GOAL (topic /goal_pose, frame map) - set by CLICKING on the map_live.py web map (or RViz 2D Goal Pose).
  - With a route (-p route:=/root/temp/training/route.npz, made with make_route.py):
      the car follows the LAP to the lap point nearest the goal, and STOPS when there (< goal_tol).
      The network gets a "sub-goal" = the lap point 'lookahead' m from the car (not past the goal).
      -p loop:=true -> with NO goal, keep driving laps forever.
  - Without a route: the network gets the goal position directly (only suitable when the path is clear).
  - Cancel goal: button on the web (topic /goal_cancel) -> stop.
RACE MODE (-p race_laps:=1): place the car on the start line, press Select -> the car drives N laps along the route
  then STOPS at the start point, printing each lap time. Press Select again = race again.
"""
import collections
import math
import os
import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import Empty
from sensor_msgs.msg import Joy, LaserScan
import tf2_ros

from policy_common import (CAM_MAX, GOAL_H, cam_feature, detect_objects, goal_feature, image_to_array, mlp_forward,
                           policy_forward, reduce_scan, scan_feature, scale_K, shrink_color, shrink_depth,
                           world_to_robot, FC_H, FC_W, floor_color_feature, floor_color_objects, in_walls, is_wall, rescale_K)
from sensor_msgs.msg import CameraInfo, Image

HERE = os.path.dirname(os.path.abspath(__file__))


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def mem_update(mem, seen, pose, now, keep=3.0, match=0.15):
    """Remember objects the camera saw (even after they leave the view / are closer than 0.55 m, which the camera
    cannot measure). seen: [(x, y, r)] in the CAR frame (x forward, y left, r half width). pose: (px, py, yaw) in
    the odom/map frame. mem: list of dicts {x, y, r, t, n} in the odom/map frame."""
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    for xr, yr, r in seen:
        mx, my = px + c * xr - s_ * yr, py + s_ * xr + c * yr
        best = min(mem, key=lambda m: math.hypot(m['x'] - mx, m['y'] - my), default=None)
        if best is not None and math.hypot(best['x'] - mx, best['y'] - my) < match:
            best['x'] = 0.5 * (best['x'] + mx)
            best['y'] = 0.5 * (best['y'] + my)
            best['r'] = max(0.5 * (best['r'] + r), 0.03)
            best['t'], best['n'] = now, best['n'] + 1
        else:
            mem.append({'x': mx, 'y': my, 'r': max(r, 0.03), 't': now, 'n': 1})
    mem[:] = [m for m in mem if now - m['t'] < keep]
    return mem


def mem_in_corridor(mem, pose, reach=0.8, half_w=0.20, min_hits=2):
    """Remembered object lying on the CAR'S UPCOMING PATH (corridor 2*half_w wide in front, reach m long).
    Returns (x, y) in the car frame of the nearest such object, or None."""
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    best = None
    for m in mem:
        if m['n'] < min_hits:                      # trust only if seen >= 2 times (guards against 1-frame false hits)
            continue
        dx, dy = m['x'] - px, m['y'] - py
        xr, yr = c * dx + s_ * dy, -s_ * dx + c * dy
        if -0.05 < xr < reach and abs(yr) - m['r'] < half_w and (best is None or xr < best[0]):
            best = (xr, yr)
    return best


def mem_side_clear(mem, pose, reach=0.8, min_hits=2):
    """Distance to remembered objects (camera, incl. LOW objects lidar misses) LEFT and RIGHT ahead."""
    left = right = float('inf')
    if pose is None:
        return left, right
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    for m in mem:
        if m['n'] < min_hits:
            continue
        dx, dy = m['x'] - px, m['y'] - py
        xr, yr = c * dx + s_ * dy, -s_ * dx + c * dy
        d = math.hypot(xr, yr)
        if -0.1 < xr < reach:
            if yr >= 0:
                left = min(left, d)
            else:
                right = min(right, d)
    return left, right


def low_objects(co, lidar_xy, tol=0.08, reach=0.9):
    """FLOOR COLOR objects that LIDAR does NOT see at the same spot = LOW objects (cans, small boxes...). Lidar always
    sees walls / tall objects. Objects touching the image edge are kept (the camera sees only part of a low object at
    the corner). Returns [(x, y)] in the CAR frame."""
    out = []
    for o in co:
        if o['dist'] > reach:
            continue
        a = math.radians(o['angle'])
        hw = 0.5 * max(float(o.get('width', 0.0)), 0.04)
        pts = [(o['dist'] * math.cos(a) - t * math.sin(a), o['dist'] * math.sin(a) + t * math.cos(a))
               for t in np.linspace(-hw, hw, 4)]
        if len(lidar_xy):
            cx, cy = o['dist'] * math.cos(a), o['dist'] * math.sin(a)
            if np.min(np.hypot(lidar_xy[:, 0] - cx, lidar_xy[:, 1] - cy)) < tol + hw:
                continue                                # lidar sees it -> tall object / wall, lidar handles it
        out += pts
    return out


def lowmem_update(mem, pts, pose, now, keep=4.0, match=0.06):
    """Remember LOW object points in the odom frame (to keep avoiding them once out of camera view / too close)."""
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    for xr, yr in pts:
        mx, my = px + c * xr - s_ * yr, py + s_ * xr + c * yr
        best = min(mem, key=lambda m: math.hypot(m['x'] - mx, m['y'] - my), default=None)
        if best is not None and math.hypot(best['x'] - mx, best['y'] - my) < match:
            best['t'], best['n'] = now, best['n'] + 1
        else:
            mem.append({'x': mx, 'y': my, 't': now, 'n': 1})
    mem[:] = [m for m in mem if now - m['t'] < keep]


def lowmem_points(mem, pose, min_hits=2):
    """Remembered LOW object points (seen >= min_hits times) -> (N, 2) in the CAR frame."""
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    out = []
    for m in mem:
        if m['n'] >= min_hits:
            dx, dy = m['x'] - px, m['y'] - py
            out.append((c * dx + s_ * dy, -s_ * dx + c * dy))
    return np.array(out, dtype=np.float64).reshape(-1, 2)


class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy_node')
        p = self.declare_parameter
        p('policy', os.path.join(HERE, 'policy_DIFFUSION_lidar_depth_anh_v3.npz'))   # default: Diffusion v3
        p('rate', 10.0)
        p('enable_button', 10)      # -1 = enable right at startup (NOT recommended)
        p('stop_dist', 0.30)        # m, object within the +/-stop_half deg zone in front closer than this -> v = 0
        p('stop_half', 20.0)        # deg: half angle of the safety zone. Manual data: +/-30 deg & 0.4 m blocks 17% of
                                    # driven steps (walls at turns); +/-20 deg & 0.30 m blocks 0.1%
        p('max_age', 1.0)           # s: color / depth image older than this -> treated as lost -> STOP
                                    # (0.3 too strict: busy Pi -> images 0.3-0.5 s late -> car stops/jerks)
        p('stop_halfw', 0.12)       # m: half width of the body corridor (0 = off). Car 0.19 m -> 0.095 + 2.5 cm margin
        p('low_mem', False)         # EXPERIMENTAL: remember LOW objects (camera sees, lidar doesn't) for body corridor.
                                    # OFF by default: on manual data -> stops ~13% of steps (camera false hits)
        p('low_keep', 4.0)          # s: how long to remember a low object after last seen
        p('steer_k', 50.0)          # curvature (1/m) per steer unit (from data: steer 0.045 -> radius ~0.45 m)
        p('fc_confirm', 3)          # safety layer trusts FLOOR COLOR objects only if seen >= N steps in a row
        p('assist', False)          # ASSIST (experimental): force steering away from remembered objects. On the car it
                                    # cornered worse (false hits on walls/floor lines) -> OFF; mem picks ESCAPE side
        p('dodge', True)            # DODGE: SMALL object (bottle, can, chair leg) lidar sees on the net's chosen path
                                    # -> change steer the LEAST to avoid it, not into walls. Off: -p dodge:=false
        p('dodge_reach', 0.8)       # m: consider small objects within this distance along the path
        p('dodge_halfw', 0.17)      # m: half width to keep clear around a small object (body 0.095 + ~7.5 cm margin)
        p('dodge_size', 0.20)       # m: lidar cluster smaller than this = small object (walls are longer -> ignored)
        p('assist_reach', 0.8)      # m: consider objects within this distance in front
        p('assist_half_w', 0.20)    # m: half width of the corridor (half car ~0.12 + 0.08 margin)
        p('assist_mem', 3.0)        # s: how long to remember an object after last seen
        p('odom_frame', 'odom')
        p('center_pulse', 0.01)     # m/s: very slow BACK pulse right after stopping to STRAIGHTEN wheels (0 = off)
        p('center_time', 0.25)      # s: length of that pulse
        p('blackbox', True)         # BLACK BOX: press OFF -> save last 3 s to hopden/ (see what car nearly hit)
        p('stats', True)            # every 5 s print stats: how many steps run / stopped and why
        p('front_deg', 180.0)       # LIDAR angle matching the car's FRONT. R2 lidar is mounted ROTATED 180 deg -> 180
        p('v_limit', 0.25)          # m/s extra limit when driving for real
        p('steer_alpha', 0.0)       # steer smoothing: 0 = off, 0.5 = medium, 0.8 = very smooth (slow)
        p('block_time', 1.5)        # s continuously blocked in front -> back up
        p('back_time', 1.5)         # s backing up
        p('back_speed', 0.2)        # m/s backing up (R2 motor doesn't turn at 0.1)
        p('escape_time', 1.0)       # s ESCAPE: after backing up, slow forward + steer to open side, then hand to net
        p('escape_speed', 0.2)      # m/s forward while escaping
        p('escape_max', 3.0)        # s: max ESCAPE length (extended while not yet past the object)
        p('escape_clear', 0.45)     # m: keep ESCAPING while an object within +/-30 deg in front is closer than this
        p('escape_keep', 6.0)       # s: blocked again within this time after last escape -> escape on the SAME side
        p('goal_tol', 0.3)          # m, goal reached (goal mode) -> stop
        p('finish_tol', 0.12)       # m, race mode: closer than finish_tol to the START LINE -> stop
        p('map_frame', 'map')
        p('base_frame', 'base_footprint')
        p('route', '')              # route.npz file -> drive laps forever
        p('race_laps', 0)           # >0: race mode N laps, stop when back at the start line
        p('loop', False)            # route given + no goal -> drive laps forever
        p('use_camera', False)      # true = use camera for safety layer + object logging (even if net uses no camera)
        p('depth_topic', '/camera/depth/image_raw')
        p('color_topic', '/camera/color/image_raw')
        p('info_topic', '/camera/depth/camera_info')
        p('chunk_m', 0.3)           # act: weight for blending old predictions exp(-m * age); larger = trust newer more
        p('lookahead', -1.0)        # m; <0 = auto = v_max * GOAL_H (same as in training)
        g = lambda n: self.get_parameter(n).value

        self.P = dict(np.load(g('policy')))
        self.scale = self.P['scale']
        self.steer_field = str(self.P['steer_field']) if 'steer_field' in self.P else 'angular.z'
        self.get_logger().info(f'Steer command sent to /cmd_vel {self.steer_field}')
        self.front_deg = float(g('front_deg'))
        self.use_goal = bool(self.P['use_goal'])
        self.stop_dist, self.v_limit, self.goal_tol = g('stop_dist'), g('v_limit'), g('goal_tol')
        self.stop_half, self.max_age = float(g('stop_half')), float(g('max_age'))
        self.dt = 1.0 / float(g('rate'))
        self.last_pred = None           # time the net last ran (drop old action chunks after a gap)
        self.t_step = []                # compute time per step (s), for logging
        self.map_frame, self.base_frame = g('map_frame'), g('base_frame')
        self.btn = g('enable_button')
        self.enabled = self.btn < 0
        self.prev_btn = 0
        self.scan360, self.scan_time = None, 0.0
        self.goal = None
        self.target = None              # index of the goal point on the lap
        self.last_log = 0.0
        self.fc_hits = 0
        self.mem = []
        self.lowmem = []                # remembered LOW objects (odom frame)
        self.pose_o = None
        self.cnt, self.cnt_t = {}, time.monotonic()
        self.bb = collections.deque(maxlen=30)          # black box: last 30 steps (3 s)
        self.last_cmd, self.phase = (0.0, 0.0), ''
        self.blocked_since = None
        self.back_until = 0.0
        self.escape_until = 0.0
        self.escape_dir = 0.0           # +1 = open on the LEFT, -1 = on the RIGHT (chosen when backing up starts)
        self.escape_t = -1e9            # time the latest back-up/escape started
        self.w_f = 0.0
        self.z = None                   # flow: fixed noise per run (deterministic, no jumping between 2 branches)
        self.chunks = []                # act: predicted action chunks [(age, (K, 2))]
        self.chunk_m = float(g('chunk_m'))
        self.route = None
        if g('route'):
            self.route = np.load(g('route'))['xy'].astype(np.float64)
            self.r_step = float(np.median(np.hypot(*np.diff(self.route, axis=0).T)))
            la = g('lookahead')
            if la <= 0 and float(self.P.get('lookahead', -1)) > 0:
                la = float(self.P['lookahead'])          # same as training --route
            self.lookahead = la if la > 0 else max(0.4, float(self.scale[0]) * GOAL_H)
            self.r_idx = None           # index of the lap point nearest the car
            self.loop = bool(g('loop'))
            self.race_laps = int(g('race_laps'))
            self.total_adv = 0              # total points passed since the start
            self.racing = False
            self.laps, self.passed = 0, 0
            self.get_logger().info(f'LAP: {len(self.route)} points, length '
                                   f'{len(self.route) * self.r_step:.1f} m, lookahead {self.lookahead:.2f} m')

        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        # Gamepad read in a SEPARATE THREAD: /joy arrives 20x/s (idle L2/R2 = 1.0 -> joy_node sends nonstop); the busy
        # main thread (net + camera) reads ~1 msg/loop -> queue overflows, Select presses dropped -> can't turn OFF.
        self.joy_presses, self.joy_done, self.prev_btn = 0, 0, 0
        self.joy_node = rclpy.create_node('policy_node_joy')
        self.joy_node.create_subscription(Joy, '/joy', self.on_joy, 50)
        self.joy_exec = rclpy.executors.SingleThreadedExecutor()
        self.joy_exec.add_node(self.joy_node)
        threading.Thread(target=self.spin_joy, daemon=True).start()
        self.create_timer(0.05, self.handle_joy)     # handle presses in the main thread (<= 0.05 s + 1 loop)
        self.steer_centered, self.center_until = True, 0.0
        self.create_timer(0.05, self.finish_center)   # wheel-straightening pulse over -> full stop
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.create_subscription(Empty, '/goal_cancel', self.on_cancel, 10)
        self.n_cam = int(self.P['n_cam']) if 'n_cam' in self.P else 0
        self.cam_cfg = {'cam_h': float(self.P.get('cam_h', 0.15)), 'pitch_deg': float(self.P.get('cam_pitch', 0.0)),
                        'h_lo': float(self.P.get('cam_hlo', 0.03))}
        self.depth, self.depth_time, self.camK = None, 0.0, None
        self.img_sess, self.color, self.color_time = None, None, 0.0
        self.n_fc = int(self.P['n_fc']) if 'n_fc' in self.P else 0
        self.fc_pitch = float(self.P['fc_pitch']) if 'fc_pitch' in self.P else self.cam_cfg['pitch_deg']
        self.img_hw = (FC_H, FC_W)
        if 'img_enc' in self.P:                          # net uses COLOR IMAGES (ONNX encoder)
            path = os.path.join(os.path.dirname(os.path.abspath(g('policy'))), str(self.P['img_enc']))
            self.img_hw = tuple(int(v) for v in self.P['img_hw'])
            self.img_sess = self.load_onnx(path)
        if 'img_enc' in self.P or self.n_fc or g('use_camera'):
            self.create_subscription(Image, g('color_topic'), self.on_color, qos_profile_sensor_data)
        if self.n_cam or self.n_fc or g('use_camera'):      # floor color also needs camera_info (K)
            self.create_subscription(Image, g('depth_topic'), self.on_depth, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, g('info_topic'), self.on_info, qos_profile_sensor_data)
            self.get_logger().info(f'CAMERA: {g("depth_topic")} (net uses camera: {bool(self.n_cam)}, '
                                   f'height {self.cam_cfg["cam_h"]} m, pitch {self.cam_cfg["pitch_deg"]} deg)')
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.create_timer(1.0 / g('rate'), self.step)
        self.get_logger().info(
            f'Load {g("policy")} (net={str(self.P.get("arch", "mlp"))}, goal={self.use_goal}, v_max={self.scale[0]:.2f}, '
            f'w_max={self.scale[1]:.2f}). OFF - press button {self.btn} to enable.')

    # ---------- callbacks ----------
    def on_depth(self, m):
        try:
            self.depth = shrink_depth(image_to_array(m))
            self.depth_time = time.monotonic()
        except ValueError as e:
            self.log(str(e))

    def load_onnx(self, path):
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
            self.get_logger().info(f'Image encoder (onnxruntime): {path}')
            return lambda img: sess.run(None, {'image': img})[0]
        except ImportError:
            import cv2
            net = cv2.dnn.readNetFromONNX(path)
            self.get_logger().info(f'Image encoder (OpenCV dnn): {path}')

            def run(img):
                net.setInput(img)
                return net.forward()
            return run

    def on_color(self, m):
        try:
            c = image_to_array(m)
            self.color = shrink_color(c, self.img_hw[1], self.img_hw[0])
            self.color_time = time.monotonic()
        except ValueError as e:
            self.log(str(e))

    def on_info(self, m):
        if self.camK is None:
            self.camK = scale_K(list(m.k), m.width, m.height)

    def color_ok(self):
        return self.color is not None and time.monotonic() - self.color_time < self.max_age

    def colorK(self):
        return rescale_K(self.camK, (80, 60), (self.color.shape[1], self.color.shape[0]))

    def cam_ok(self):
        return self.depth is not None and self.camK is not None and time.monotonic() - self.depth_time < self.max_age

    def on_scan(self, m):
        self.scan360 = reduce_scan(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max)
        self.scan_time = time.monotonic()

    def spin_joy(self):
        """Gamepad thread. Errors on node shutdown (Ctrl+C, context closed) -> exit silently."""
        try:
            self.joy_exec.spin()
        except BaseException:
            pass

    def on_joy(self, m):
        """GAMEPAD THREAD: only counts presses (rising edge) - doesn't touch car state (thread safety)."""
        if self.btn < 0 or self.btn >= len(m.buttons):
            return
        b = m.buttons[self.btn]
        if b == 1 and self.prev_btn == 0:
            self.joy_presses += 1
        self.prev_btn = b

    def handle_joy(self):
        """MAIN THREAD: apply the counted Select presses (ON / OFF)."""
        while self.joy_done < self.joy_presses:
            self.joy_done += 1
            self.toggle()

    def toggle(self):
        """Select pressed: self-driving ON <-> OFF."""
        self.enabled = not self.enabled
        self.get_logger().info('>>> AUTODRIVE: ON' if self.enabled else '<<< AUTODRIVE: OFF')
        self.chunks = []
        self.z = None
        if not self.enabled:
            self.publish(0.0, 0.0)
            self.save_blackbox()
        elif self.route is not None:
            self.r_idx = None           # re-enabled -> find position on the lap again
            if self.race_laps > 0:
                self.racing = True
                self.total_adv, self.laps, self.passed = 0, 0, 0
                self.start_xy = None
                self.t_start = self.t_lap = time.monotonic()
                self.get_logger().info(f'>>> START: racing {self.race_laps} laps')

    def on_goal(self, m):
        self.goal = (m.pose.position.x, m.pose.position.y)
        msg = f'New goal: x={self.goal[0]:.2f}, y={self.goal[1]:.2f}'
        if self.route is not None:
            d = np.hypot(*(self.route - np.array(self.goal)).T)
            self.target = int(np.argmin(d))
            msg += f' -> lap point {d.min():.2f} m from goal'
            if d.min() > 0.5:
                msg += ' (goal FAR from lap: car stops at nearest lap point)'
                self.goal = tuple(self.route[self.target])
        self.get_logger().info(msg)

    def on_cancel(self, _m):
        self.goal = None
        self.publish(0.0, 0.0)
        self.get_logger().info('Goal CANCELLED -> stop')

    def get_pose(self):
        try:
            t = self.tf_buf.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
            return (t.transform.translation.x, t.transform.translation.y,
                    yaw_from_quat(t.transform.rotation))
        except Exception:
            return None

    def route_goal(self, pose):
        """Find the lap point nearest the car (search around the previous index so it doesn't jump to another
        section), then take the point lookahead m ahead."""
        n = len(self.route)
        p = np.array(pose[:2])
        if self.r_idx is None:
            idx = np.arange(n)                                  # first time: search the whole lap
        else:
            win = int(1.5 / self.r_step)                        # search within +/-1.5 m of the previous spot
            idx = (self.r_idx + np.arange(-win // 3, win)) % n
        d = np.hypot(*(self.route[idx] - p).T)
        new = int(idx[int(np.argmin(d))])
        if self.r_idx is not None:
            adv = (new - self.r_idx) % n
            if adv < n // 2:
                self.passed += adv
                self.total_adv += adv
                if self.passed >= n:
                    self.passed -= n
                    self.laps += 1
                    now = time.monotonic()
                    t_lap = now - getattr(self, 't_lap', now)
                    self.t_lap = now
                    self.get_logger().info(f'*** Lap {self.laps} done: {t_lap:.1f} s')
        self.r_idx = new
        if float(d.min()) > 1.0:
            self.log(f'WARNING: car off the lap by {float(d.min()):.2f} m')
        ahead = int(round(self.lookahead / self.r_step))
        if self.racing:                                         # end of race: sub-goal not past the line
            ahead = min(ahead, max(int(0.3 / self.r_step), self.race_laps * n - self.total_adv))
        elif self.goal is not None and self.target is not None:
            ahead = min(ahead, (self.target - new) % n)       # not past the goal
        return self.route[(new + ahead) % n]

    def ensemble(self, out):
        """Action chunking: blend (temporal ensembling) the predictions for the CURRENT step."""
        K = len(out) // 2
        if K <= 1:
            return out
        self.chunks = [(age + 1, c) for age, c in self.chunks if age + 1 < K]
        self.chunks.append((0, out.reshape(K, 2)))
        wts = np.array([np.exp(-self.chunk_m * age) for age, _ in self.chunks])
        acts = np.array([c[age] for age, c in self.chunks])
        return (wts[:, None] * acts).sum(0) / wts.sum()

    def publish(self, v, w):
        """Send a command. Car STOPPED -> return front wheels to STRAIGHT. The R2 board does NOT update the steering
        angle when v = 0, so right after stopping send one very slow back pulse (center_pulse m/s, center_time s,
        ~2-3 mm) with steer = 0 so the servo turns straight."""
        now = time.monotonic()
        if abs(float(v)) < 1e-3:
            w = 0.0
            self.last_cmd = (0.0, 0.0)
            pv = self.get_parameter('center_pulse').value
            if pv > 0 and not self.steer_centered:      # just stopped -> start the wheel-straightening pulse
                self.steer_centered = True
                self.center_until = now + self.get_parameter('center_time').value
            if pv > 0 and now < self.center_until:
                return self._send(-pv, 0.0)
            return self._send(0.0, 0.0)
        self.steer_centered = False
        self.center_until = 0.0
        self.last_cmd = (float(v), float(w))
        self._send(v, w)

    def finish_center(self):
        """Wheel-straightening pulse over (when nobody calls publish anymore, e.g. OFF / goal reached) -> full stop."""
        if self.center_until and time.monotonic() >= self.center_until:
            self.center_until = 0.0
            self._send(0.0, 0.0)

    def _send(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        part, axis = self.steer_field.split('.')
        setattr(getattr(msg, part), axis, float(w))
        self.pub.publish(msg)

    def sector(self, robot_deg, half=30.0):
        """Minimum distance in a CAR angle zone (0 = front, + = left), +/-half deg.
        Converted to lidar angle via front_deg (lidar mounted rotated 180 deg)."""
        c = np.arange(360) - 179.5                        # centers of the 1-deg bins of scan360 (lidar angle)
        rel = (c - (robot_deg + self.front_deg) + 180.0) % 360.0 - 180.0
        return float(self.scan360[np.abs(rel) <= half].min())

    def scan_xy_all(self, reach=1.2):
        """Lidar points closer than reach -> (N, 2) in the CAR frame (x forward, y left)."""
        a = np.deg2rad(np.arange(360) - 179.5 - self.front_deg)
        m = self.scan360 < reach
        return np.stack([self.scan360[m] * np.cos(a[m]), self.scan360[m] * np.sin(a[m])], 1)

    def small_xy(self, reach):
        """Lidar pts in SMALL clusters (< dodge_size) closer than reach -> (N, 2) car frame. Walls (long) dropped."""
        r = np.asarray(self.scan360, float)
        a = np.deg2rad(np.arange(360) - 179.5 - self.front_deg)
        ok = np.isfinite(r) & (r > 0.05) & (r < reach + 0.3)
        x, y = r * np.cos(a), r * np.sin(a)
        lab = -np.ones(360, int)
        c = -1
        for i in range(360):
            if not ok[i]:
                continue
            j = i - 1
            if i > 0 and ok[j] and math.hypot(x[i] - x[j], y[i] - y[j]) < 0.06:
                lab[i] = lab[j]
            else:
                c += 1
                lab[i] = c
        if ok[0] and ok[359] and lab[0] != lab[359] and math.hypot(x[0] - x[359], y[0] - y[359]) < 0.06:
            lab[lab == lab[359]] = lab[0]
        size_max = self.get_parameter('dodge_size').value
        out = []
        for l in set(lab[lab >= 0].tolist()):
            m = lab == l
            if math.hypot(np.ptp(x[m]), np.ptp(y[m])) < size_max and r[m].min() < reach:
                out.append(np.stack([x[m], y[m]], 1))
        return np.concatenate(out) if out else np.zeros((0, 2))

    def arc_s(self, xy, w, hw, reach):
        """Path length (m) to the first point within the +/-hw band along the arc of steer w, or inf."""
        if len(xy) == 0:
            return float('inf')
        x, y = xy[:, 0], xy[:, 1]
        k = self.get_parameter('steer_k').value * float(w)
        if abs(k) < 1e-3:
            s, lat = x, np.abs(y)
        else:
            R = 1.0 / k
            lat = np.abs(np.hypot(x, y - R) - abs(R))
            th = np.arctan2(y - R, x)
            phi = (th + math.pi / 2) % (2 * math.pi) if k > 0 else (math.pi / 2 - th) % (2 * math.pi)
            s = abs(R) * phi
        hit = (lat < hw) & (s > 0.0) & (s < reach)
        return float(s[hit].min()) if hit.any() else float('inf')

    def dodge_w(self, w):
        """DODGE: small object on the path of steer w -> the steer CLOSEST to w that avoids it, with the body corridor
        (all lidar points) not getting shorter (no turning into walls). Keeps the chosen side until past the object."""
        g = self.get_parameter
        reach, hw = g('dodge_reach').value, g('dodge_halfw').value
        sp = self.small_xy(reach)
        if self.arc_s(sp, w, hw, reach) == float('inf'):
            self.dodge_side = 0.0
            return w
        full = float(self.scale[1])
        ap = self.scan_xy_all(1.0)
        body = g('stop_halfw').value
        base = min(self.arc_s(ap, w, body, 1.0), 1.0)
        side = getattr(self, 'dodge_side', 0.0)
        best = None
        for sides in (((side,), (-side,)) if side else ((1.0, -1.0),)):   # side already chosen -> keep it (no wobbling)
            for n in range(1, 13):
                d = n * 0.6 * full / 12
                for sgn in sides:
                    wc = float(np.clip(w + sgn * d, -full, full))
                    if self.arc_s(sp, wc, hw, reach) < float('inf'):
                        continue
                    room = min(self.arc_s(ap, wc, body, 1.0), 1.0)
                    if room < min(base, 0.6) - 1e-6:
                        continue
                    if best is None or room > best[0]:
                        best = (room, wc, sgn)
                if best:
                    break
            if best:
                break
        if best is None:                               # object already at the car's side, no option wide enough:
            if side > 0:                               # dodging LEFT -> don't steer back RIGHT (into the object)
                return max(w, 0.0)
            if side < 0:
                return min(w, 0.0)
            return w                                   # not dodging yet -> keep net command (safety layer handles it)
        self.dodge_side = best[2]
        o = sp[np.argmin(np.hypot(sp[:, 0], sp[:, 1]))]
        self.get_logger().info(f'DODGE: small obj @ ({o[0]:.2f}, {o[1]:+.2f}) m -> steer {w:+.3f} -> {best[1]:+.3f} '
                               f'({"LEFT" if best[2] > 0 else "RIGHT"})', throttle_duration_sec=0.5)
        return best[1]

    def corridor_hit(self, w, extra=None):
        """Lidar point INSIDE THE BODY CORRIDOR (+/-stop_halfw) along the arc of steer w.
        Returns (path length m, angle deg) of the earliest hit, or (inf, 0)."""
        hw = self.get_parameter('stop_halfw').value
        if hw <= 0:
            return float('inf'), 0.0, False
        ang = np.deg2rad(np.arange(360) - 179.5 - self.front_deg)
        m = self.scan360 < 1.0
        r, a = self.scan360[m], ang[m]
        x, y = r * np.cos(a), r * np.sin(a)
        src = np.zeros(len(x), dtype=bool)               # True = remembered LOW object point
        if extra is not None and len(extra):
            x, y = np.concatenate([x, extra[:, 0]]), np.concatenate([y, extra[:, 1]])
            src = np.concatenate([src, np.ones(len(extra), dtype=bool)])
            a = np.arctan2(y, x)
        if len(x) == 0:
            return float('inf'), 0.0, False
        k = self.get_parameter('steer_k').value * float(w)
        if abs(k) < 1e-3:
            s, lat = x, np.abs(y)
        else:
            R = 1.0 / k                                     # turning center (0, R), + = left
            lat = np.abs(np.hypot(x, y - R) - abs(R))
            th = np.arctan2(y - R, x)
            phi = (th + math.pi / 2) % (2 * math.pi) if k > 0 else (math.pi / 2 - th) % (2 * math.pi)
            s = abs(R) * phi
        hit = (lat < hw) & (s > 0.0) & (s < 1.0)
        if not hit.any():
            return float('inf'), 0.0, False
        i = int(np.argmin(np.where(hit, s, np.inf)))
        ad = (math.degrees(a[i]) + 180.0) % 360.0 - 180.0
        return float(s[i]), ad, bool(src[i])

    def sector_angle(self, half):
        """Angle (deg, + = left) of the nearest lidar point within +/-half deg in front of the car."""
        c = np.arange(360) - 179.5
        rel = (c - self.front_deg + 180.0) % 360.0 - 180.0
        m = np.abs(rel) <= half
        return float(rel[m][int(np.argmin(self.scan360[m]))])

    # ---------- control loop ----------
    def step(self):
        """Guard: any error in a step -> STOP the car, log it, retry next step (node doesn't die mid-run)."""
        self.handle_joy()                # OFF pressed while running -> stop in this very step
        if not self.enabled:
            return
        t0 = time.monotonic()
        try:
            self.phase = ''
            self._step()
            self.record()
            self.stats()
        except Exception as e:
            self.publish(0.0, 0.0)
            self.chunks, self.last_pred = [], None
            self.get_logger().error(f'ERROR in control loop -> STOP: {type(e).__name__}: {e}',
                                    throttle_duration_sec=1.0)
            return
        self.t_step.append(time.monotonic() - t0)
        if len(self.t_step) >= 50:
            mean, worst = float(np.mean(self.t_step)), float(np.max(self.t_step))
            self.t_step = []
            if worst > 0.8 * self.dt:
                self.get_logger().warn(f'SLOW compute: avg {mean * 1000:.0f} ms, max {worst * 1000:.0f} ms / step '
                                       f'(cycle {self.dt * 1000:.0f} ms) -> lower rate or disable some cameras')

    def _step(self):
        if self.scan360 is None or time.monotonic() - self.scan_time > 0.5:
            self.publish(0.0, 0.0)
            self.count('STOP lidar stale')
            return self.log('Lidar data lost -> STOP')

        x = scan_feature(self.scan360)
        if self.use_goal:
            pose = self.get_pose()
            if pose is None:
                self.publish(0.0, 0.0)
                self.count('STOP not localized')
                return self.log('Not localized (AMCL) -> STOP')
            if self.goal is not None:
                rel_final = world_to_robot(pose, self.goal)
                if math.hypot(rel_final[0], rel_final[1]) < self.goal_tol:
                    self.publish(0.0, 0.0)
                    self.goal, self.target = None, None
                    return self.get_logger().info('*** GOAL REACHED -> STOP. Click on the web to set a new goal')
            if self.racing:
                if getattr(self, 'start_xy', None) is None:
                    self.start_xy = (pose[0], pose[1])          # line = where the car was when Select was pressed
                sub = self.route_goal(pose)
                n_all = self.race_laps * len(self.route)
                d_start = math.hypot(pose[0] - self.start_xy[0], pose[1] - self.start_xy[1])
                near_end = self.total_adv > n_all - int(1.0 / self.r_step)   # < 1 m left along the lap
                if near_end:
                    sub = np.array(self.start_xy)               # aim straight at the start line
                if (near_end and d_start < self.get_parameter('finish_tol').value) or \
                        self.total_adv > n_all + int(0.5 / self.r_step):
                    self.publish(0.0, 0.0)
                    self.racing = False
                    self.enabled = False
                    self.start_xy = None
                    return self.get_logger().info(
                        f'*** FINISH: {self.race_laps} laps, total {time.monotonic() - self.t_start:.1f} s '
                        f'-> STOP. Press Select to race again')
            elif self.route is not None and (self.goal is not None or self.loop):
                sub = self.route_goal(pose)            # sub-goal on the lap
            elif self.goal is not None:
                sub = self.goal
            else:
                self.publish(0.0, 0.0)
                return self.log('No goal -> STOP (click the map on the web to set a goal)')
            rel = world_to_robot(pose, sub)
            x = np.concatenate([x, goal_feature(rel)])
        if self.n_cam:                                   # [lidar | goal | camera] same as in training
            if not self.cam_ok():
                self.publish(0.0, 0.0)
                self.count('STOP depth stale')
                return self.log(f'Net needs CAMERA but depth image stale / missing -> STOP')
            x = np.concatenate([x, cam_feature(self.depth, self.camK, **self.cam_cfg)])
        if self.n_fc:                                    # [... | obstacles by FLOOR COLOR] same as in training
            if not self.color_ok() or self.camK is None:
                self.publish(0.0, 0.0)
                self.count('STOP color stale')
                return self.log('Net needs COLOR IMAGE (floor color) but image stale / missing -> STOP')
            x = np.concatenate([x, floor_color_feature(self.color, self.colorK(), self.cam_cfg['cam_h'],
                                                       self.fc_pitch, n=self.n_fc)])
        if self.img_sess is not None:                    # [... | image features] same as in training
            if not self.color_ok():
                self.publish(0.0, 0.0)
                self.count('STOP color stale')
                return self.log('Net needs COLOR IMAGE but no image from color_topic -> STOP')
            img = (self.color.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            x = np.concatenate([x, np.asarray(self.img_sess(np.ascontiguousarray(img)))[0].astype(np.float32)])

        if str(self.P.get('arch', 'mlp')) in ('flow', 'diffusion') and self.z is None:
            self.z = np.random.standard_normal(int(self.P['act_dim'])).astype(np.float32)
        now = time.monotonic()
        fresh = self.last_pred is None or now - self.last_pred > max(5.0 * self.dt, 0.5)   # 1 slow step keeps chunks
        if fresh:                                       # gap (just enabled / sensor lost / error): drop old predictions
            self.chunks = []
        self.last_pred = now
        v, w = self.ensemble(policy_forward(self.P, x[None, :], self.z)[0]) * self.scale
        v = float(np.clip(v, -self.v_limit, self.v_limit))

        # Safety layer: check +/-stop_half deg in front (1-deg bins: centers -179.5..179.5)
        front = self.sector(0.0, self.stop_half)        # +/-stop_half deg in front of the CAR
        why = f'lidar @ {self.sector_angle(self.stop_half):+.0f} deg'   # source of the stop (for logging)
        a_ = self.get_parameter('steer_alpha').value
        w_next = float(w) if fresh else a_ * self.w_f + (1 - a_) * float(w)   # steer about to be sent
        escaping = now < self.escape_until and now >= self.back_until     # ESCAPING: pick steer by clear corridor
        cam_txt = ''
        low_pts = []                                    # LOW objects (camera sees, lidar doesn't) this step, car frame
        dwalls = []
        seen = []                                       # objects the camera sees this step, car frame (x, y, r)
        if self.cam_ok():                               # camera also sees objects LOWER than the lidar
            objs = detect_objects(self.depth, self.camK, near=CAM_MAX, **self.cam_cfg)
            dwalls = [o_ for o_ in objs if is_wall(o_)]
            objs = [o_ for o_ in objs if not is_wall(o_)]
            seen += [(o_['dist'], o_['dist'] * math.tan(math.radians(o_['angle'])), 0.5 * o_['width']) for o_ in objs]
            if objs:
                o = min(objs, key=lambda o_: o_['dist'])
                cam_txt = f" | cam: {len(objs)} obj, nearest {o['dist']:.2f} m @ {o['angle']:+.0f} deg"
                ctr = [o_ for o_ in objs if abs(o_['angle']) < self.stop_half]
                if ctr:
                    oc = min(ctr, key=lambda o_: o_['dist'])
                    if oc['dist'] < front:
                        front, why = oc['dist'], f"depth @ {oc['angle']:+.0f} deg, width {oc.get('width', 0) * 100:.0f} cm"
        if self.camK is not None and self.color_ok() and (self.n_fc or self.get_parameter('use_camera').value):
            co, _, _ = floor_color_objects(self.color, self.colorK(), self.cam_cfg['cam_h'],
                                           self.fc_pitch, near=CAM_MAX)
            if self.get_parameter('low_mem').value:      # non-wall object the lidar doesn't see = LOW object
                low_pts = low_objects([o_ for o_ in co if not is_wall(o_)], self.scan_xy_all())
            co = [o_ for o_ in co if not is_wall(o_) and not in_walls(o_, dwalls)]   # LOW objects / depth can't measure
            seen += [(o_['dist'], o_['dist'] * math.tan(math.radians(o_['angle'])), 0.5 * o_['width']) for o_ in co]
            if co:
                o = min(co, key=lambda o_: o_['dist'])
                cam_txt += f" | floor color: {len(co)} obj, nearest {o['dist']:.2f} m @ {o['angle']:+.0f} deg"
                ctr = [o_['dist'] for o_ in co if abs(o_['angle']) < self.stop_half]
                self.fc_hits = self.fc_hits + 1 if ctr else 0
                if ctr and self.fc_hits >= self.get_parameter('fc_confirm').value:   # trust only if seen in a row
                    oc = min((o_ for o_ in co if abs(o_['angle']) < self.stop_half), key=lambda o_: o_['dist'])
                    if oc['dist'] < front:
                        front, why = oc['dist'], f"color @ {oc['angle']:+.0f} deg, width {oc.get('width', 0) * 100:.0f} cm"
            else:
                self.fc_hits = 0
        self.pose_o = self.odom_pose()
        low_xy = None
        if self.pose_o is not None:
            mem_update(self.mem, seen, self.pose_o, time.monotonic(), keep=self.get_parameter('assist_mem').value)
            if self.get_parameter('low_mem').value:
                lowmem_update(self.lowmem, low_pts, self.pose_o, time.monotonic(), keep=self.get_parameter('low_keep').value)
                low_xy = lowmem_points(self.lowmem, self.pose_o, min_hits=3)
        if escaping:
            self.check_escape_side(low_xy)
            w_next, self.esc_room = self.escape_w(low_xy)
            self.w_esc = w_next
        cd, ca, is_low = self.corridor_hit(w_next, low_xy)   # body corridor: CORNER / SIDE + remembered LOW objs
        if cd < front:
            front, why = cd, f"body corridor: {'LOW object (mem)' if is_low else 'lidar'} @ {ca:+.0f} deg"
        rear = self.sector(180.0)
        now = time.monotonic()
        turn = 0.5 * float(self.scale[1])                       # same units as the net's steer command
        if now < self.back_until:                       # 1) BACKING UP
            if rear < 0.2:
                self.back_until = 0.0
                self.escape_until = now + self.get_parameter('escape_time').value
            else:
                want = self.escape_dir * turn                   # want the nose to turn toward the open side (+ = left)
                if self.steer_field == 'linear.y':
                    want = -want    # linear.y = STEER ANGLE: in reverse, steering right turns the nose left
                self.publish(-self.get_parameter('back_speed').value, want)
                self.count('BACK UP')
                return self.log(f'BACK UP: front {front:.2f} m, rear {rear:.2f} m')
        if now < self.escape_until:                     # 2) ESCAPE: slow forward, steer toward the open side
            if front < self.stop_dist:
                self.escape_until = 0.0                         # still blocked -> let the safety layer handle it
            else:
                self.chunks, self.w_f = [], 0.0                 # drop old predictions (from before backing up)
                if not escaping:                                # backing up just ended this step
                    self.check_escape_side(low_xy)
                    self.w_esc, self.esc_room = self.escape_w(low_xy)
                w_e = self.w_esc
                self.publish(min(self.get_parameter('escape_speed').value, self.v_limit), w_e)
                g = self.get_parameter
                if now + self.dt >= self.escape_until and self.sector(0.0, 30.0) < g('escape_clear').value \
                        and now - self.escape_t < g('back_time').value + g('escape_max').value:
                    self.escape_until = now + 1.5 * self.dt           # not past the object yet -> keep escaping
                self.count('ESCAPE')
                return self.log(f'ESCAPE: {"LEFT" if self.escape_dir > 0 else "RIGHT"}, steer {w_e:+.3f} '
                                f'(clear {getattr(self, "esc_room", 0.0):.2f} m), front {front:.2f} m')
        if front < self.stop_dist and v > 0:
            v = 0.0
            self.count('SAFETY v=0')
            self.log(f'SAFETY: obstacle ahead {front:.2f} m ({why}) | left60 {self.sector(60.0):.2f} m, '
                     f'right60 {self.sector(-60.0):.2f} m, net steer {w:+.3f} -> v = 0')
            if self.blocked_since is None:
                self.blocked_since = now
            elif now - self.blocked_since > self.get_parameter('block_time').value and rear > 0.3:
                self.back_until = now + self.get_parameter('back_time').value
                self.escape_until = self.back_until + self.get_parameter('escape_time').value   # backed up -> ESCAPE
                self.blocked_since = None
                if now - self.escape_t > self.get_parameter('escape_keep').value or self.escape_dir == 0.0:
                    self.escape_dir = self.free_side()
                self.escape_t = now                                 # blocked again soon -> keep the old escape side
                self.esc_side_checked = False                       # ESCAPE start: recompare sides
                self.chunks, self.w_f = [], 0.0
                self.get_logger().warn(f'Blocked too long -> BACK UP then ESCAPE to the '
                                       f'{"LEFT" if self.escape_dir > 0 else "RIGHT"}')
        else:
            self.blocked_since = None
        a = self.get_parameter('steer_alpha').value
        self.w_f = float(w) if fresh else a * self.w_f + (1 - a) * float(w)   # low-pass filter on steer
        w = self.w_f
        self.assisted = False
        if self.get_parameter('dodge').value and v > 0:
            w2 = self.dodge_w(w)
            self.assisted = w2 != w
            w = w2
        if self.get_parameter('assist').value and v > 0:
            w = self.assist(seen, w)
        self.publish(v, w)
        if v > 0:
            self.count('DODGE' if self.assisted else 'run')
        self.log(f'v={v:+.2f} w={w:+.2f} | front={front:.2f} m' + cam_txt)

    def odom_pose(self):
        try:
            t = self.tf_buf.lookup_transform(self.get_parameter('odom_frame').value, self.base_frame,
                                             rclpy.time.Time())
            return (t.transform.translation.x, t.transform.translation.y, yaw_from_quat(t.transform.rotation))
        except Exception:
            return self.get_pose()

    def check_escape_side(self, low_xy=None):
        """Start of ESCAPE (after backing up): compare the longest clear body corridor of both sides. Other side
        clearly more open (>= 0.25 m) -> switch escape side (e.g. the chosen side faces a wall)."""
        if getattr(self, 'esc_side_checked', True):
            return
        self.esc_side_checked = True
        cur = self.escape_w(low_xy)[1]
        self.escape_dir = -self.escape_dir
        other = self.escape_w(low_xy)[1]
        if other >= cur + 0.25:
            self.get_logger().warn(f'ESCAPE: switching to {"LEFT" if self.escape_dir > 0 else "RIGHT"} '
                                   f'(clear {other:.2f} m, old side only {cur:.2f} m)')
        else:
            self.escape_dir = -self.escape_dir

    def escape_w(self, low_xy=None):
        """ESCAPE: try steer levels toward the escape side (full lock .. slightly opposite), pick the one with the
        longest clear BODY CORRIDOR (up to 1 m). No longer always full lock -> doesn't drive into the opposite wall.
        Returns (steer command, clear distance m)."""
        full = float(self.scale[1])
        best = None
        for f in (1.0, 0.75, 0.5, 0.25, 0.0, -0.25):
            w = self.escape_dir * f * full
            d = min(self.corridor_hit(w, low_xy)[0], 1.0)
            key = (round(d, 1), -abs(f - 0.75))            # longer clearance first; ties -> prefer ~3/4 lock
            if best is None or key > best[0]:
                best = (key, w, d)
        return best[1], best[2]

    def free_side(self):
        """Which side is MORE OPEN: lidar (tall objects, walls) + remembered camera objects (LOW objects lidar misses).
        +1 = LEFT, -1 = RIGHT."""
        ml, mr = mem_side_clear(self.mem, getattr(self, 'pose_o', None))
        left = min(self.sector(60.0), ml)
        right = min(self.sector(-60.0), mr)
        return 1.0 if left > right else -1.0

    def assist(self, seen, w):
        """ASSIST: object (even one already out of camera view) on the car's path -> steer AWAY from it.
        Only increases steering away; if the net already avoids strongly enough, keep the net's command."""
        pose = self.pose_o
        if pose is None:
            return w
        reach = self.get_parameter('assist_reach').value
        hit = mem_in_corridor(self.mem, pose, reach=reach, half_w=self.get_parameter('assist_half_w').value)
        if hit is None:
            return w
        xr, yr = hit
        if abs(yr) > 0.03:
            away = -1.0 if yr > 0 else 1.0              # object on the LEFT (y > 0) -> steer RIGHT
        else:                                           # object dead center: steer toward the more open lidar side
            away = self.free_side()
        k = float(np.clip((reach - xr) / max(reach - 0.3, 0.1), 0.3, 1.0))   # closer -> steer harder
        want = away * k * float(self.scale[1])
        w2 = max(w, want) if away > 0 else min(w, want)
        if abs(w2 - w) > 1e-4:
            self.assisted = True
            self.log(f'ASSIST: obj {xr:.2f} m, offset {yr:+.2f} m -> steer {"LEFT" if away > 0 else "RIGHT"} '
                     f'(net {w:+.3f} -> {w2:+.3f})')
        return w2

    def count(self, k):
        self.cnt[k] = self.cnt.get(k, 0) + 1
        self.phase = k

    def record(self):
        """Black box: record 1 step (command just sent, lidar, clearance in 5 directions, small color image)."""
        if not self.get_parameter('blackbox').value or self.scan360 is None:
            return
        self.bb.append({'t': time.monotonic(), 'v': self.last_cmd[0], 'w': self.last_cmd[1], 'phase': self.phase,
                        'scan': self.scan360.copy(), 'pose': self.pose_o if self.pose_o is not None else (np.nan,) * 3,
                        'zones': [self.sector(a, h) for a, h in ((75, 15), (40, 20), (0, 20), (-40, 20), (-75, 15))],
                        'color': None if self.color is None else self.color.copy()})

    def save_blackbox(self):
        """OFF pressed: save the last 3 s to hopden/tat_<time>.npz + print a summary (1 line per 0.3 s)."""
        if not self.get_parameter('blackbox').value or not self.bb:
            return
        try:
            recs = list(self.bb)
            self.bb.clear()
            t0 = recs[-1]['t']
            self.get_logger().warn('BLACK BOX (last 3 s) - clear (m): left90 | left40 | FRONT | right40 | right90')
            for r in recs[::3] + ([recs[-1]] if (len(recs) - 1) % 3 else []):
                z = r['zones']
                self.get_logger().warn(f"  {r['t'] - t0:+5.1f}s v={r['v']:+.2f} w={r['w']:+.3f} | {z[0]:.2f} | {z[1]:.2f} | "
                                       f"{z[2]:.2f} | {z[3]:.2f} | {z[4]:.2f} | {r['phase']}")
            d = os.path.join(HERE, 'hopden')
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, time.strftime('tat_%Y%m%d_%H%M%S.npz'))
            col = [r['color'] for r in recs]
            np.savez_compressed(path, t=np.array([r['t'] - t0 for r in recs]),
                                cmd=np.array([(r['v'], r['w']) for r in recs]),
                                scan=np.array([r['scan'] for r in recs]), zones=np.array([r['zones'] for r in recs]),
                                phase=np.array([r['phase'] for r in recs]),
                                pose=np.array([r['pose'] for r in recs], dtype=np.float64),
                                color=np.array(col) if all(c is not None for c in col) else np.zeros(0))
            self.get_logger().warn(f'BLACK BOX saved: {path}')
        except Exception as e:
            self.get_logger().error(f'BLACK BOX error: {e}')

    def stats(self):
        if not self.get_parameter('stats').value or time.monotonic() - self.cnt_t < 5.0:
            return
        n = sum(self.cnt.values())
        if n:
            txt = ', '.join(f'{k} {v * 100 // n}%' for k, v in sorted(self.cnt.items(), key=lambda kv: -kv[1]))
            self.get_logger().info(f'[5 s] {n} steps: {txt}')
        self.cnt, self.cnt_t = {}, time.monotonic()

    def log(self, s):
        if time.monotonic() - self.last_log > 1.0:
            self.get_logger().info(s)
            self.last_log = time.monotonic()


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:                         # always stop the car on exit, EVEN if the node dies from an error
        try:
            node._send(0.0, 0.0)         # program exit: FULL STOP right away (no wheel-straightening pulse)
        except Exception:
            pass
        try:
            node.joy_exec.shutdown(timeout_sec=0.5)
            node.joy_node.destroy_node()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
