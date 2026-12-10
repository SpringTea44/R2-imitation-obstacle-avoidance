#!/usr/bin/env python3
"""
map_live.py - View the LIVE MAP in the laptop's browser (no RViz / VNC needed)

Run (inside the container, while gmapping or cartographer is running):
    python3 /root/temp/map_live.py
Open on the laptop:  http://192.168.1.11:8080   (auto-refreshes every second)

Shows: the map (/map) + car position & heading (TF map -> base_footprint, red arrow).
CLICK on the map -> set a GOAL (publishes /goal_pose for policy_node, drawn as a green X).
"Cancel goal" button -> publishes /goal_cancel.
"Set car pose" button -> click where the car is, then click a point ahead of its nose -> /initialpose for AMCL
(car need not be at the mapping start point). -p route:=/root/temp/training/route.npz -> draws the route (blue).
Parameters: --ros-args -p port:=8080 -p base_frame:=base_footprint -p max_size:=1000
The image is auto-cropped around the walls and scaled to fit the browser window.
"""
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from nav_msgs.srv import GetMap
from std_msgs.msg import Empty
import tf2_ros

try:
    import cv2
except ImportError:
    cv2 = None

PAGE = b"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Live map</title>
<style>body{margin:0;background:#222;color:#ddd;font-family:sans-serif;text-align:center}
img{height:88vh;width:auto;max-width:98vw;object-fit:contain;image-rendering:pixelated;margin-top:8px}</style></head>
<body><div><span id="info">loading...</span> | Click the map to set a GOAL
<button onclick="fetch('/cancel')">Cancel goal</button>
<button onclick="setPose()">Set car pose</button></div><img id="m" src="/map.png">
<script>
let mode='goal', p1=null;
function setPose(){mode='pose1';document.getElementById('info').textContent=
 'SET CAR POSE: click WHERE THE CAR IS on the map';}
document.getElementById('m').addEventListener('click',e=>{const m=e.target;
const px=(e.offsetX*m.naturalWidth/m.clientWidth).toFixed(1), py=(e.offsetY*m.naturalHeight/m.clientHeight).toFixed(1);
const show=t=>document.getElementById('info').textContent=t;
if(mode=='pose1'){p1=[px,py];mode='pose2';show('Now click a point AHEAD OF THE CAR NOSE (sets heading)');return;}
if(mode=='pose2'){mode='goal';fetch('/pose?px='+p1[0]+'&py='+p1[1]+'&qx='+px+'&qy='+py).then(r=>r.text()).then(show);return;}
fetch('/goal?px='+px+'&py='+py).then(r=>r.text()).then(show);});
setInterval(()=>{const i=new Image();i.onload=()=>{document.getElementById('m').src=i.src;};
i.src='/map.png?t='+Date.now();},1000);
</script></body></html>"""


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def render(grid, pose, max_size=800, margin=20, goal=None, route=None):
    """OccupancyGrid -> (BGR image, view). Crops around the walls (+margin cells) for easier viewing.
    pose = (x, y, yaw) in the map frame, or None (no TF yet).
    view = parameters to convert image pixels <-> map coordinates (used on mouse clicks)."""
    w, h = grid.info.width, grid.info.height
    res = grid.info.resolution
    ox, oy = grid.info.origin.position.x, grid.info.origin.position.y
    d = np.array(grid.data, dtype=np.int16).reshape(h, w)      # row 0 = smallest y
    img = np.full((h, w), 205, np.uint8)            # unknown = gray
    img[d == 0] = 254                               # free = white
    img[(d > 0) & (d < 65)] = 180
    img[d >= 65] = 0                                # obstacle = black

    # crop region: around obstacle cells (and around the car if present)
    rows, cols = np.nonzero(d >= 65)
    if len(rows):
        r0, r1 = max(0, rows.min() - margin), min(h, rows.max() + margin + 1)
        c0, c1 = max(0, cols.min() - margin), min(w, cols.max() + margin + 1)
    else:
        r0, r1, c0, c1 = 0, h, 0, w
    img = img[r0:r1, c0:c1]
    img = np.flipud(img)                            # so that +y points up
    ch, cw = img.shape
    s = max(1, int(max_size / max(ch, cw)))
    img = np.repeat(np.repeat(img, s, axis=0), s, axis=1)
    bgr = np.stack([img] * 3, axis=-1).copy()
    view = dict(ox=ox, oy=oy, res=res, c0=c0, r0=r0, ch=ch, s=s)
    if cv2 is None:
        return bgr, view

    def to_px(x, y):
        return (int(((x - ox) / res - c0) * s), int((ch - ((y - oy) / res - r0)) * s))

    if route is not None and len(route) > 1:
        pts = np.array([to_px(x, y) for x, y in route], np.int32)
        cv2.polylines(bgr, [pts], True, (255, 150, 0), 2)
    if goal is not None:
        gx, gy = to_px(*goal)
        r = max(8, int(0.1 / res * s))
        cv2.line(bgr, (gx - r, gy - r), (gx + r, gy + r), (0, 170, 0), 4)
        cv2.line(bgr, (gx - r, gy + r), (gx + r, gy - r), (0, 170, 0), 4)
    if pose is not None:
        x, y, yaw = pose
        col = (x - ox) / res - c0
        row = (y - oy) / res - r0
        px, py = int(col * s), int((ch - row) * s)
        L = max(20, int(0.35 / res * s))
        tip = (int(px + L * math.cos(yaw)), int(py - L * math.sin(yaw)))
        cv2.circle(bgr, (px, py), max(7, int(0.12 / res * s)), (0, 0, 255), -1)
        cv2.arrowedLine(bgr, (px, py), tip, (0, 0, 255), 3, tipLength=0.35)
        txt = f'car: x={x:+.2f} y={y:+.2f} m  heading={math.degrees(yaw):+.0f} deg'
        color = (0, 120, 0)
    else:
        txt = 'NO TF map -> car YET (AMCL has no initial pose?)'
        color = (0, 0, 255)
    cv2.putText(bgr, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return bgr, view


def px_to_map(view, px, py):
    """Image point (pixel) -> map coordinates (m). Inverse of to_px in render()."""
    col = px / view['s']
    row = view['ch'] - py / view['s']
    return ((col + view['c0']) * view['res'] + view['ox'],
            (row + view['r0']) * view['res'] + view['oy'])


class MapLive(Node):
    def __init__(self):
        super().__init__('map_live')
        self.declare_parameter('port', 8080)
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('max_size', 1000)
        self.declare_parameter('route', '')
        self.base = self.get_parameter('base_frame').value
        self.max_size = self.get_parameter('max_size').value
        self.grid = None
        self.png = None
        self.view = None
        self.goal = None
        self.route = None
        if self.get_parameter('route').value:
            self.route = np.load(self.get_parameter('route').value)['xy']
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.cancel_pub = self.create_publisher(Empty, '/goal_cancel', 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.lock = threading.Lock()
        # 2 subscriptions to receive the map from BOTH sources:
        #  - gmapping / cartographer: publish /map continuously, VOLATILE
        #  - map_server (AMCL localization): publishes /map ONCE, TRANSIENT_LOCAL (kept for late joiners)
        for dur in (DurabilityPolicy.VOLATILE, DurabilityPolicy.TRANSIENT_LOCAL):
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=dur)
            self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.create_timer(1.0, self.update)
        # Fallback: no /map received on the topic -> ask map_server directly via its service
        self.map_cli = self.create_client(GetMap, '/map_server/map')
        self.map_future = None
        self.t0 = time.monotonic()

    def on_map(self, m):
        self.grid = m

    def ask_map_service(self):
        if self.map_future is not None:
            if self.map_future.done():
                res = self.map_future.result()
                self.map_future = None
                if res is not None and res.map.info.width > 0:
                    self.grid = res.map
                    self.get_logger().info('Got the map via service /map_server/map')
            return
        if time.monotonic() - self.t0 > 3.0 and self.map_cli.service_is_ready():
            self.map_future = self.map_cli.call_async(GetMap.Request())

    def pose(self):
        try:
            t = self.tf_buf.lookup_transform('map', self.base, rclpy.time.Time())
            return (t.transform.translation.x, t.transform.translation.y,
                    yaw_from_quat(t.transform.rotation))
        except Exception:
            return None

    def send_goal(self, px, py):
        if self.view is None:
            return 'No map yet'
        x, y = px_to_map(self.view, px, py)
        m = PoseStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(x), float(y)
        m.pose.orientation.w = 1.0
        self.goal_pub.publish(m)
        self.goal = (x, y)
        self.get_logger().info(f'Goal set: x={x:+.2f} y={y:+.2f}')
        return f'Goal set: x={x:+.2f} y={y:+.2f} m'

    def send_pose(self, px, py, qx, qy):
        """Set the AMCL initial pose: (px,py) = where the car is, (qx,qy) = a point ahead of its nose."""
        if self.view is None:
            return 'No map yet'
        x, y = px_to_map(self.view, px, py)
        x2, y2 = px_to_map(self.view, qx, qy)
        yaw = math.atan2(y2 - y, x2 - x)
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.pose.pose.position.x, m.pose.pose.position.y = float(x), float(y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.25          # 0.5 m
        cov[35] = 0.07                  # ~15 deg
        m.pose.covariance = cov
        for _ in range(3):              # publish a few times to be safe (like timeout pub -r 2)
            m.header.stamp = self.get_clock().now().to_msg()
            self.pose_pub.publish(m)
            time.sleep(0.2)
        self.get_logger().info(f'Car pose set: x={x:+.2f} y={y:+.2f} heading={math.degrees(yaw):+.0f} deg')
        return f'Car pose set: x={x:+.2f} y={y:+.2f} hdg={math.degrees(yaw):+.0f} deg. Drive 1-2 m slowly so AMCL fits'

    def cancel(self):
        self.cancel_pub.publish(Empty())
        self.goal = None
        return 'Goal cancelled'

    def update(self):
        if self.grid is None:
            self.ask_map_service()
            self.get_logger().info('Waiting for /map ...', throttle_duration_sec=5.0)
            return
        bgr, view = render(self.grid, self.pose(), self.max_size, goal=self.goal, route=self.route)
        self.view = view
        ok, buf = cv2.imencode('.png', bgr)
        if ok:
            with self.lock:
                self.png = buf.tobytes()


def make_handler(node):
    class H(BaseHTTPRequestHandler):
        def text(self, t):
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write(t.encode())

        def do_GET(self):
            if self.path.startswith('/goal?'):
                q = parse_qs(urlparse(self.path).query)
                return self.text(node.send_goal(float(q['px'][0]), float(q['py'][0])))
            if self.path.startswith('/pose?'):
                q = parse_qs(urlparse(self.path).query)
                f = lambda k: float(q[k][0])
                return self.text(node.send_pose(f('px'), f('py'), f('qx'), f('qy')))
            if self.path.startswith('/cancel'):
                return self.text(node.cancel())
            if self.path.startswith('/map.png'):
                with node.lock:
                    data = node.png
                if data is None:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(PAGE)

        def log_message(self, *a):
            pass
    return H


def main():
    if cv2 is None:
        print('OpenCV (cv2) missing. Install: pip3 install opencv-python-headless')
        return
    rclpy.init()
    node = MapLive()
    port = node.get_parameter('port').value
    srv = ThreadingHTTPServer(('0.0.0.0', port), make_handler(node))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f'Open on the laptop: http://192.168.1.11:{port}   (Ctrl+C to stop)')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    srv.shutdown()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()