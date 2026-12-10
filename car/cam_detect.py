#!/usr/bin/env python3
"""
cam_detect.py - Depth camera test: detect OBSTACLES in front of the car (no training needed).

How: depth image -> 3D coordinates per point -> drop FLOOR (height < h_lo) and points too high (> h_hi)
-> adjacent image columns with an object closer than 'near' m = 1 OBJECT -> distance, angle, width, box.

Prints to the console, publishes the image with boxes drawn on /cam_detect/image, and VIEW IN THE LAPTOP BROWSER:
    http://192.168.1.11:8090      (parameter web_port; 0 = off)
Auto-measure camera height + angle: -p calib:=true  (keep the floor CLEAR 0.7-2.5 m ahead)
View the DEPTH image: -p view:=depth   (near = bright, black = camera cannot measure)
Record a demo video: -p video:=/root/temp/cam_detect.avi  (Ctrl+C to stop and save)

Run (inside docker, while the camera driver is running):
    python3 /root/temp/training/cam_detect.py --ros-args -p cam_h:=0.15
Parameters: cam_h (m, MEASURED with a ruler from floor to camera center), pitch (deg tilted down), near (m, default 1.0)
"""
import array
import math
import warnings
import threading
import time
import zlib
import struct
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from policy_common import (CAM_MAX, cam_obstacle_mask, detect_objects, estimate_floor, floor_color_objects, floor_model,
                           image_to_array, in_walls, is_wall, scale_K,
                           shrink_color, shrink_depth)

SCALE = 4      # view image: 80x60 -> 320x240
VW, VH = 80 * SCALE, 60 * SCALE

try:
    import cv2
except ImportError:
    cv2 = None


def png_bytes(img):
    """RGB uint8 (H, W, 3) -> PNG (no OpenCV needed)."""
    h, w = img.shape[:2]
    raw = b''.join(b'\x00' + img[y].tobytes() for y in range(h))
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b''))


PAGE = b'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>cam_detect R2</title>
<style>body{background:#222;color:#eee;font-family:sans-serif;text-align:center}
img{width:640px;max-width:95vw;image-rendering:pixelated;border:1px solid #555}</style></head>
<body><h3>R2 camera detect</h3><img id="v" src="/frame.png"><p id="t"></p>
<script>
const v=document.getElementById('v'),t=document.getElementById('t');
function nx(){fetch('/info').then(r=>r.text()).then(s=>t.textContent=s).catch(()=>{});
 const i=new Image();i.onload=()=>{v.src=i.src;setTimeout(nx,150)};i.onerror=()=>setTimeout(nx,500);
 i.src='/frame.png?'+Date.now();}
nx();
</script></body></html>'''


class _Srv(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class CamDetect(Node):
    def __init__(self):
        super().__init__('cam_detect')
        p = self.declare_parameter
        p('depth_topic', '/camera/depth/image_raw')
        p('color_topic', '/camera/color/image_raw')
        p('info_topic', '/camera/depth/camera_info')
        p('cam_h', 0.15)
        p('pitch', 0.0)
        p('h_lo', 0.03)             # m: lower points = FLOOR (dropped). Floor not measured -> may lower to 0.01
        p('near', 1.0)              # m: only report objects closer than this (Astra measures from ~0.5 m)
        p('view', 'color')          # color = color image | depth = DEPTH image (near = bright, NO reading = black)
        p('smooth', 5)              # frames for depth median filter (anti-noise / box flicker); 1 = off
        p('min_cols', 3)            # object must be >= this many image columns wide (of 80) to count
        p('fc_pitch', 999.0)        # FLOOR COLOR angle (deg); 999 = use 'pitch'. See 'SUGGESTED fc_pitch' in log
        p('color_detect', True)     # also detect by FLOOR COLOR (YELLOW box): low / close / no-depth objects
        p('show_walls', True)       # draw WALLS with gray boxes (not counted as objects)
        p('calib', False)           # true = AUTO-MEASURE cam_h and pitch from the floor (keep 0.7-2.5 m ahead clear)
        p('web_port', 8090)         # view in the laptop browser; 0 = off
        p('video', '')              # .avi path to record a demo video (needs OpenCV)
        g = lambda n: self.get_parameter(n).value
        self.cfg = {'cam_h': float(g('cam_h')), 'pitch_deg': float(g('pitch')), 'h_lo': float(g('h_lo'))}
        self.near = float(g('near'))
        self.view = str(g('view'))
        self.calib, self.calib_hist = bool(g('calib')), []
        self.n_smooth, self.min_cols = max(1, int(g('smooth'))), int(g('min_cols'))
        self.show_walls = bool(g('show_walls'))
        self.color_det_on = bool(g('color_detect'))
        fp = float(g('fc_pitch'))
        self.fc_pitch = self.cfg['pitch_deg'] if fp > 900 else fp
        self.fc_hist = []
        self.Kraw, self.color_det, self.fm, self.cobjs = None, None, None, []
        self.dbuf, self.tracks, self.walls = [], [], []
        self.K, self.color, self.last = None, None, 0.0
        self.create_subscription(Image, g('depth_topic'), self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, g('color_topic'), self.on_color, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g('info_topic'), self.on_info, qos_profile_sensor_data)
        self.pub = self.create_publisher(Image, '/cam_detect/image', 1)
        self.frame, self.info_txt, self.lock = None, 'Waiting for image...', threading.Lock()
        self.color_full = None
        self.writer = None
        if g('video'):
            if cv2 is None:
                self.get_logger().warn('No OpenCV -> cannot record video')
            else:
                self.writer = cv2.VideoWriter(g('video'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (VW, VH))
                self.get_logger().info(f'Recording video -> {g("video")} (Ctrl+C to save)')
        port = int(g('web_port'))
        if port > 0:
            node = self

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    if self.path.startswith('/frame'):
                        with node.lock:
                            f = node.frame
                        if f is None:
                            self.send_response(503)
                            self.end_headers()
                            return
                        body, ct = f
                    elif self.path.startswith('/info'):
                        body, ct = node.info_txt.encode('utf-8'), 'text/plain; charset=utf-8'
                    else:
                        body, ct = PAGE, 'text/html; charset=utf-8'
                    self.send_response(200)
                    self.send_header('Content-Type', ct)
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
            srv = _Srv(('0.0.0.0', port), H)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.get_logger().info(f'VIEW IN LAPTOP BROWSER: http://192.168.1.11:{port}')
        self.get_logger().info(f'Waiting for depth from {g("depth_topic")} ... (camera height {self.cfg["cam_h"]} m)')

    def on_info(self, m):
        if self.Kraw is None:
            self.Kraw = (list(m.k), m.width, m.height)
        if self.K is None:
            self.K = scale_K(list(m.k), m.width, m.height)
            self.get_logger().info(f'K (80x60): {np.round(self.K, 1).tolist()}')

    def on_color(self, m):
        try:
            c = image_to_array(m)
            self.color = shrink_color(c)
            self.color_det = shrink_color(c, 160, 120)
            fy, fx = max(c.shape[0] // VH, 1), max(c.shape[1] // VW, 1)
            self.color_full = c[:VH * fy:fy, :VW * fx:fx]
        except ValueError:
            pass

    def on_depth(self, m):
        if self.K is None:
            return
        d = shrink_depth(image_to_array(m))
        self.dbuf = (self.dbuf + [d])[-self.n_smooth:]
        if len(self.dbuf) > 1:                         # temporal median, ignoring 0 points (no reading)
            st = np.stack(self.dbuf)
            st = np.where(st > 0, st, np.nan)
            with warnings.catch_warnings():                  # all-NaN cell -> harmless warning, ignore
                warnings.simplefilter('ignore', RuntimeWarning)
                med = np.nanmedian(st, axis=0)
            valid = (~np.isnan(st)).sum(0) * 2 > len(self.dbuf)     # measured in > half of the frames
            d = np.where(valid & np.isfinite(med), med, 0.0).astype(np.float32)
        allo = self.smooth_objs(detect_objects(d, self.K, near=self.near, min_cols=self.min_cols, **self.cfg))
        objs = [o for o in allo if not is_wall(o)]
        if self.color_det_on and self.color_det is not None and self.Kraw is not None:
            K2 = scale_K(self.Kraw[0], self.Kraw[1], self.Kraw[2], 160, 120)
            cfg = {'cam_h': self.cfg['cam_h'], 'pitch_deg': self.fc_pitch}
            co, _, fm = floor_color_objects(self.color_det, K2, fm=self.fm, near=self.near, **cfg)
            nb = floor_model(self.color_det)                 # slowly update floor color (lighting changes)
            if self.fm is None:
                self.fm = nb
            elif not any(o['box'][3] > 120 * 0.85 for o in co):   # bottom strip has no object -> trustworthy
                self.fm = {'c': 0.9 * self.fm['c'] + 0.1 * nb['c'], 'i': 0.9 * self.fm['i'] + 0.1 * nb['i']}
            co = [o for o in co if not is_wall(o) and not in_walls(o, self.walls)]
            fx2, fy2, cx2, cy2 = [float(v) for v in K2]
            keep = []
            for o in co:                                   # seen by both methods -> suggest fc_pitch, hide dup box
                dup = [q for q in objs if abs(q['angle'] - o['angle']) < 6 and 0.6 < q['dist'] < 1.6]
                if dup:
                    q = min(dup, key=lambda q_: abs(q_['angle'] - o['angle']))
                    row = math.degrees(math.atan((o['box'][3] - cy2) / fy2))
                    self.fc_hist = (self.fc_hist + [math.degrees(math.atan(self.cfg['cam_h'] / q['dist'])) - row])[-60:]
                else:
                    keep.append(o)
            self.cobjs = keep
        self.walls = [o for o in allo if is_wall(o)]
        now = time.monotonic()
        if self.calib:
            r = estimate_floor(d, self.K)
            if r is not None and 0.05 < r[0] < 0.5 and abs(r[1]) < 30:
                self.calib_hist = (self.calib_hist + [r[:2]])[-30:]
            if now - getattr(self, 'last_cal', 0.0) > 1.0:
                self.last_cal = now
                if len(self.calib_hist) >= 5:
                    h_, p_ = np.median(np.array(self.calib_hist), axis=0)
                    self.get_logger().info(f'CALIB: cam_h = {h_:.3f} m, pitch = {p_:+.1f} deg (+ = tilted down) '
                                           f'| using cam_h={self.cfg["cam_h"]}, pitch={self.cfg["pitch_deg"]}')
                else:
                    self.get_logger().info('CALIB: no reading yet - put car ON THE FLOOR, keep 0.7-2.5 m ahead CLEAR '
                                           '(no objects, no table legs), floor not too shiny')
        if now - self.last > 0.5:
            self.last = now
            if objs:
                s = ' | '.join(f"#{k + 1}: {o['dist']:.2f} m, {o['angle']:+.0f} deg, width {o['width']:.2f} m"
                               for k, o in enumerate(objs))
                self.get_logger().info(f'{len(objs)} OBJECTS: {s}')
            if len(self.fc_hist) >= 10:
                self.get_logger().info(f'SUGGESTED fc_pitch = {np.median(self.fc_hist):+.1f} deg (FLOOR COLOR dist '
                                       f'matches DEPTH; currently {self.fc_pitch:+.1f})')
            if self.cobjs:
                self.get_logger().info('FLOOR COLOR: ' + ' | '.join(
                    f"M{k + 1}: {o['dist']:.2f} m, {o['angle']:+.0f} deg" for k, o in enumerate(self.cobjs)))
            else:
                self.get_logger().info(f'No objects within {self.near} m')
        self.publish_view(d, objs)

    def smooth_objs(self, objs, a=0.6):
        """Match objects to the previous frame's objects (close angle) -> smooth box/distance; a new object must
        appear in 2 consecutive frames to be shown; an object missing < 3 frames is kept (anti-flicker)."""
        out, used = [], set()
        for t in self.tracks:
            t['miss'] += 1
        for o in objs:
            best = min((t for t in self.tracks if id(t) not in used and abs(t['angle'] - o['angle']) < 8),
                       key=lambda t: abs(t['angle'] - o['angle']), default=None)
            if best is None:
                self.tracks.append(dict(o, hits=1, miss=0))
                continue
            used.add(id(best))
            best['span'], best['edge'], best['wall'] = o.get('span', 0.0), o.get('edge', False), o.get('wall', False)
            best['slab'] = o.get('slab', False)
            for k in ('dist', 'angle', 'width'):
                best[k] = a * best[k] + (1 - a) * o[k]
            best['box'] = tuple(int(round(a * b + (1 - a) * c)) for b, c in zip(best['box'], o['box']))
            best['hits'] += 1
            best['miss'] = 0
        self.tracks = [t for t in self.tracks if t['miss'] < 3]
        out = [t for t in self.tracks if t['hits'] >= 2]
        return sorted(out, key=lambda t: -t['angle'])                # left -> right

    def publish_view(self, d, objs):
        if self.view != 'depth' and self.color_full is not None and self.color_full.shape[:2] == (VH, VW):
            img = self.color_full.copy()                    # color image 320x240 (sharper)
        else:                                               # no color image -> draw depth image
            gray = (255 * (1 - np.clip(d / CAM_MAX, 0, 1)) * (d > 0)).astype(np.uint8)
            img = np.repeat(np.repeat(np.repeat(gray[:, :, None], 3, axis=2), SCALE, 0), SCALE, 1)
        _, mask = cam_obstacle_mask(d, self.K, max_r=self.near, **self.cfg)
        mask = np.repeat(np.repeat(mask, SCALE, 0), SCALE, 1)
        img[mask] = (0.5 * img[mask] + [0, 0, 127]).astype(np.uint8)      # tint obstacle points blue
        walls = self.walls if self.show_walls else []
        for o in walls + objs:
            col = (150, 150, 150) if o in walls else (255, 0, 0)
            u0, v0, u1, v1 = [c * SCALE for c in o['box']]
            u1, v1 = u1 + SCALE - 1, v1 + SCALE - 1
            for t in range(2):                                              # red box, 2 px thick
                img[v0 + t, u0:u1 + 1] = img[v1 - t, u0:u1 + 1] = col
                img[v0:v1 + 1, u0 + t] = img[v0:v1 + 1, u1 - t] = col
        for k, o in enumerate(self.cobjs):                                  # objects by FLOOR COLOR: YELLOW box
            u0, v0, u1, v1 = [c * 2 for c in o['box']]
            u1, v1 = min(u1 + 1, VW - 1), min(v1 + 1, VH - 1)
            for t in range(2):
                img[min(v0 + t, VH - 1), u0:u1 + 1] = img[max(v1 - t, 0), u0:u1 + 1] = (255, 220, 0)
                img[v0:v1 + 1, min(u0 + t, VW - 1)] = img[v0:v1 + 1, max(u1 - t, 0)] = (255, 220, 0)
            if cv2 is not None:
                t_ = f"M{k + 1} {o['dist']:.2f}m"
                cv2.putText(img, t_, (u0, min(v1 + 12, VH - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t_, (u0, min(v1 + 12, VH - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 220, 0), 1, cv2.LINE_AA)
        if cv2 is not None:                                                 # write distance on the box
            for k, o in enumerate(objs):                                     # index + 2 text lines INSIDE the box
                u0, v0 = o['box'][0] * SCALE + 3, o['box'][1] * SCALE
                for j, t in enumerate((f"#{k + 1} {o['dist']:.2f}m", f"{o['angle']:+.0f}deg")):
                    y = v0 + 13 + 13 * j
                    cv2.putText(img, t, (u0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, t, (u0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
        txt = (' | '.join(f"#{k + 1}: {o['dist']:.2f} m, {o['angle']:+.0f} deg, width {o['width']:.2f} m"
                          for k, o in enumerate(objs)) or f'No objects within {self.near} m')
        if self.walls:
            txt += f'  ||  walls: {len(self.walls)}'
        if self.cobjs:
            txt += '  ||  FLOOR COLOR: ' + ', '.join(f"M{k + 1} {o['dist']:.2f} m {o['angle']:+.0f} deg"
                                                 for k, o in enumerate(self.cobjs))
        txt += (f"  ||  using cam_h={self.cfg['cam_h']:.3f} m, pitch={self.cfg['pitch_deg']:+.1f} deg, "
                f"h_lo={self.cfg['h_lo']:.3f} m, fc_pitch={self.fc_pitch:+.1f} deg"
                + (f" (suggested {np.median(self.fc_hist):+.1f})" if len(self.fc_hist) >= 10 else ''))
        c = d[20:40, 30:50]                                  # CENTER region of the image
        ok = c[c > 0]
        txt += (f'  ||  image center: nearest depth {ok.min():.2f} m, {100 * ok.size / c.size:.0f}% points measured'
                if ok.size else '  ||  image center: NO depth reading')
        with self.lock:
            if cv2 is not None:
                ok, buf = cv2.imencode('.jpg', img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
                self.frame = (buf.tobytes(), 'image/jpeg')
            else:
                self.frame = (png_bytes(img), 'image/png')
            self.info_txt = txt
        if self.writer is not None:
            self.writer.write(np.ascontiguousarray(img[:, :, ::-1]))
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'
        msg.height, msg.width = img.shape[:2]
        msg.encoding, msg.step = 'rgb8', img.shape[1] * 3
        msg.data = array.array('B', img.tobytes())
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = CamDetect()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if node.writer is not None:
        node.writer.release()
        print('Video saved')
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
