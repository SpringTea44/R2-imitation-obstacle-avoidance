"""
policy_common.py - Preprocessing SHARED by training (laptop) and real runs (robot).
Must be identical in both places, otherwise the model "sees" different data than during training.
Numpy only (runs on Python 3.8 / ROS2 Foxy).
"""
import math

import numpy as np

N_RAW = 360      # number of angle bins in data_recorder (1 deg/bin)
N_BINS = 90      # reduced to 90 bins (4 deg/bin) as network input
MAX_R = 4.0      # m: beyond 4 m is irrelevant for obstacle avoidance -> clip to 4
GOAL_H = 2.0     # s: training "goal" = robot position 2 s later (hindsight goal)
G_MAX = 1.5      # m: clip goal distance, normalize to [-1, 1]


def reduce_scan(ranges, angle_min, angle_inc, range_min, range_max, n=N_RAW):
    """LaserScan -> n equal angle bins over -180..180 deg, each bin takes the minimum distance.
    Bins with no valid point = range_max. (Same as data_recorder.py.)"""
    out = np.full(n, range_max, dtype=np.float32)
    width = 2 * math.pi / n
    for i, r in enumerate(ranges):
        if math.isinf(r) or math.isnan(r) or not (range_min <= r <= range_max):
            continue
        th = angle_min + i * angle_inc
        k = int(((th + math.pi) % (2 * math.pi)) / width) % n
        if r < out[k]:
            out[k] = r
    return out


def scan_feature(scan360):
    """(..., 360) meters -> (..., 90) in [0, 1]. Min-pool 4 bins, clip at MAX_R."""
    s = np.minimum(np.asarray(scan360, dtype=np.float32), MAX_R)
    s = s.reshape(*s.shape[:-1], N_BINS, N_RAW // N_BINS).min(axis=-1)
    return s / MAX_R


def world_to_robot(pose, goal_xy):
    """Convert goal point (map) to robot coordinates: x = forward, y = left."""
    x, y, yaw = pose
    dx, dy = goal_xy[0] - x, goal_xy[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=np.float32)


def goal_feature(rel_xy):
    """Goal vector (m, robot frame) -> clip length to G_MAX, normalize to [-1, 1]."""
    rel = np.asarray(rel_xy, dtype=np.float32)
    d = float(np.hypot(rel[0], rel[1]))
    if d > G_MAX:
        rel = rel * (G_MAX / d)
    return rel / G_MAX


def mlp_forward(params, x):
    """Run the exported network (pure numpy, no PyTorch needed on the robot).
    params: dict W0,b0,W1,b1,... ; ReLU on hidden layers, tanh on the output layer."""
    n_layers = int(params['n_layers'])
    h = x
    for i in range(n_layers):
        h = h @ params[f'W{i}'].T + params[f'b{i}']
        h = np.maximum(h, 0.0) if i < n_layers - 1 else np.tanh(h)
    return h


def _conv1d_circ(x, W, b):
    """x (N, C, L), W (O, C, k), b (O,) -> (N, O, L). Circular padding (360 deg lidar wraps around)."""
    k = W.shape[2]
    p = k // 2
    xp = np.concatenate([x[:, :, -p:], x, x[:, :, :p]], axis=2)
    L = x.shape[2]
    idx = np.arange(L)[:, None] + np.arange(k)[None, :]          # (L, k)
    win = xp[:, :, idx]                                           # (N, C, L, k)
    return np.einsum('nclk,ock->nol', win, W) + b[None, :, None]


def _maxpool1d(x, s):
    N, C, L = x.shape
    return x[:, :, :L - L % s].reshape(N, C, L // s, s).max(axis=3)


def cnn_forward(params, x):
    """1D-CNN network: lidar 90 bins -> 2 circular conv layers -> concat with goal -> output MLP."""
    nb = int(params['n_bins'])
    pools = [int(v) for v in params['pools']]
    h = x[:, None, :nb].astype(np.float32)
    for i, ps in enumerate(pools):
        h = np.maximum(_conv1d_circ(h, params[f'C{i}'], params[f'c{i}']), 0.0)
        h = _maxpool1d(h, ps)
    h = np.concatenate([h.reshape(len(x), -1), x[:, nb:]], axis=1)
    return mlp_forward(params, h)


def _layernorm(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def act_forward(params, x):
    """Transformer + action chunking (simplified ACT).
    Tokens: CLS + 15 lidar chunks (6 bins/chunk) + 1 goal token -> 2 encoder layers (pre-norm)
    -> CLS -> MLP -> K action steps (v0, w0, v1, w1, ...)."""
    nb, ps = int(params['n_bins']), int(params['patch'])
    nl, nh = int(params['n_tf']), int(params['heads'])
    N = len(x)
    lid = x[:, :nb].astype(np.float32).reshape(N, nb // ps, ps)
    tok = [np.repeat(params['cls'][None, None, :], N, 0), lid @ params['Ep'].T + params['ep']]
    if x.shape[1] > nb:
        tok.append((x[:, nb:] @ params['Eg'].T + params['eg'])[:, None, :])
    h = np.concatenate(tok, axis=1) + params['pos'][None, :sum(t.shape[1] for t in tok)]
    D = h.shape[-1]
    dh = D // nh
    for i in range(nl):
        z = _layernorm(h, params[f'L{i}g1'], params[f'L{i}b1'])
        qkv = z @ params[f'L{i}Wqkv'].T + params[f'L{i}bqkv']          # (N, T, 3D)
        q, k, v = np.split(qkv, 3, axis=-1)
        T = h.shape[1]
        q = q.reshape(N, T, nh, dh).transpose(0, 2, 1, 3)
        k = k.reshape(N, T, nh, dh).transpose(0, 2, 1, 3)
        v = v.reshape(N, T, nh, dh).transpose(0, 2, 1, 3)
        att = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = (att @ v).transpose(0, 2, 1, 3).reshape(N, T, D)
        h = h + o @ params[f'L{i}Wo'].T + params[f'L{i}bo']
        z = _layernorm(h, params[f'L{i}g2'], params[f'L{i}b2'])
        z = np.maximum(z @ params[f'L{i}W1'].T + params[f'L{i}c1'], 0.0)
        h = h + z @ params[f'L{i}W2'].T + params[f'L{i}c2']
    h = _layernorm(h[:, 0], params['gF'], params['bF'])
    return mlp_forward(params, h)


def time_embed(t, n=8):
    """t (N,) in [0,1] -> (N, 2n) sin/cos (same as train.py)."""
    f = np.exp(np.linspace(0.0, np.log(100.0), n)).astype(np.float32)
    a = np.asarray(t, np.float32)[:, None] * f[None, :]
    return np.concatenate([np.sin(a), np.cos(a)], axis=1)


def flow_forward(params, x, z=None, steps=None):
    """Flow Matching policy: start from noise z ~ N(0, I), Euler-integrate
    da/dt = v(a, t, observation) from t = 0 -> 1, giving a normalized action in [-1, 1].
    Fixed z -> deterministic result (always picks the same branch when there are 2 ways to avoid)."""
    nb = int(params['n_bins'])
    pools = [int(v) for v in params['pools']]
    A = int(params['act_dim'])
    S = int(steps if steps else params['steps'])
    N = len(x)
    h = x[:, None, :nb].astype(np.float32)
    for i, ps in enumerate(pools):
        h = _maxpool1d(np.maximum(_conv1d_circ(h, params[f'C{i}'], params[f'c{i}']), 0.0), ps)
    h = np.concatenate([h.reshape(N, -1), x[:, nb:]], axis=1)
    obs = np.maximum(h @ params['Fo_W'].T + params['Fo_b'], 0.0)          # observation features
    a = (np.random.standard_normal((N, A)).astype(np.float32) if z is None
         else np.broadcast_to(np.asarray(z, np.float32), (N, A)).copy())
    nv = int(params['n_layers'])
    for k in range(S):
        t = np.full(N, k / S, np.float32)
        u = np.concatenate([obs, a, time_embed(t)], axis=1)
        for i in range(nv):
            u = u @ params[f'W{i}'].T + params[f'b{i}']
            if i < nv - 1:
                u = np.maximum(u, 0.0)
        a = a + u / S
    return np.clip(a, -1.0, 1.0)


def _obs_encode(params, x):
    nb = int(params['n_bins'])
    pools = [int(v) for v in params['pools']]
    h = x[:, None, :nb].astype(np.float32)
    for i, ps in enumerate(pools):
        h = _maxpool1d(np.maximum(_conv1d_circ(h, params[f'C{i}'], params[f'c{i}']), 0.0), ps)
    h = np.concatenate([h.reshape(len(x), -1), x[:, nb:]], axis=1)
    return np.maximum(h @ params['Fo_W'].T + params['Fo_b'], 0.0)


def _mlp_lin(params, u):
    nv = int(params['n_layers'])
    for i in range(nv):
        u = u @ params[f'W{i}'].T + params[f'b{i}']
        if i < nv - 1:
            u = np.maximum(u, 0.0)
    return u


def ddim_timesteps(K, S):
    return np.round(np.linspace(K - 1, 0, S)).astype(int)


def diffusion_forward(params, x, z=None, steps=None):
    """Diffusion Policy (Chi et al. 2023): network predicts the NOISE eps(a_k, k, observation).
    Inference: start from noise z, DDIM-denoise for 'steps' steps (deterministic, eta = 0) -> action in [-1, 1]."""
    A = int(params['act_dim'])
    ab = params['alpha_bar'].astype(np.float64)
    K = len(ab)
    S = int(steps if steps else params['steps'])
    N = len(x)
    obs = _obs_encode(params, x)
    a = (np.random.standard_normal((N, A)).astype(np.float32) if z is None
         else np.broadcast_to(np.asarray(z, np.float32), (N, A)).copy())
    ts = ddim_timesteps(K, S)
    for i, k in enumerate(ts):
        u = np.concatenate([obs, a, time_embed(np.full(N, k / K, np.float32))], axis=1)
        eps = _mlp_lin(params, u)
        ab_k = ab[k]
        ab_p = ab[ts[i + 1]] if i + 1 < len(ts) else 1.0
        x0 = np.clip((a - np.sqrt(1 - ab_k) * eps) / np.sqrt(ab_k), -1.0, 1.0)
        a = (np.sqrt(ab_p) * x0 + np.sqrt(1 - ab_p) * eps).astype(np.float32)
    return np.clip(a, -1.0, 1.0)


def policy_forward(params, x, z=None):
    """Pick the network type from the 'arch' field in policy.npz (missing -> legacy MLP).
    Output (N, 2*K): K = number of action steps (K = 1 for mlp/cnn)."""
    arch = str(params['arch']) if 'arch' in params else 'mlp'
    if arch == 'cnn':
        return cnn_forward(params, x)
    if arch == 'act':
        return act_forward(params, x)
    if arch == 'flow':
        return flow_forward(params, x, z)
    if arch == 'diffusion':
        return diffusion_forward(params, x, z)
    return mlp_forward(params, x)


# ================================================================ CAMERA (depth)
CAM_W, CAM_H = 80, 60      # downscaled depth image stored in the dataset (640x480 / 8)
N_CAM = 40                 # number of "obstacle per image column" values used as network input
CAM_MAX = 2.0              # m: farther counts as free


def image_to_array(msg):
    """sensor_msgs/Image -> numpy, no cv_bridge needed.
    Depth: returns meters (float32, 0 = no reading). Color: uint8 (H, W, 3) RGB."""
    enc = msg.encoding.lower()
    h, w = msg.height, msg.width
    if enc in ('16uc1', 'mono16'):
        a = np.frombuffer(bytes(msg.data), np.uint16).reshape(h, msg.step // 2)[:, :w]
        return a.astype(np.float32) / 1000.0
    if enc == '32fc1':
        a = np.frombuffer(bytes(msg.data), np.float32).reshape(h, msg.step // 4)[:, :w].copy()
        a[~np.isfinite(a)] = 0.0
        return a
    if enc in ('rgb8', 'bgr8'):
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3)
        return a[:, :, ::-1].copy() if enc == 'bgr8' else a.copy()
    raise ValueError(f'Unsupported image encoding: {msg.encoding}')


def shrink_depth(d, W=CAM_W, H=CAM_H):
    """Depth image (meters) -> (H, W): each cell takes the SMALLEST valid value (safe), 0 = none."""
    fy, fx = d.shape[0] // H, d.shape[1] // W
    b = d[:H * fy, :W * fx].reshape(H, fy, W, fx)
    b = np.where(b > 0.05, b, np.inf).min(axis=(1, 3))
    return np.where(np.isfinite(b), b, 0.0).astype(np.float32)


def shrink_color(c, W=CAM_W, H=CAM_H):
    fy, fx = c.shape[0] // H, c.shape[1] // W
    return c[:H * fy:fy, :W * fx:fx].copy()


def scale_K(K, src_w, src_h, W=CAM_W, H=CAM_H):
    """camera_info K (9 values) -> (fx, fy, cx, cy) for the downscaled image."""
    sx, sy = (src_w // W) * 1.0, (src_h // H) * 1.0
    return np.array([K[0] / sx, K[4] / sy, (K[2] + 0.5) / sx - 0.5, (K[5] + 0.5) / sy - 0.5], np.float32)


def cam_obstacle_mask(depth, K, cam_h=0.15, pitch_deg=0.0, h_lo=0.03, h_hi=0.6, max_r=CAM_MAX):
    """depth (..., H, W) meters -> (forward distance, obstacle mask).
    Obstacle = point h_lo..h_hi m above the floor (drops FLOOR and CEILING), within max_r m."""
    fx, fy, cx, cy = [float(v) for v in K]
    H, W = depth.shape[-2:]
    vv = (np.arange(H, dtype=np.float32) - cy)[:, None]
    z = depth
    y = vv * z / fy                                   # camera y axis points down
    p = math.radians(pitch_deg)                       # camera tilted down by p deg
    down = y * math.cos(p) + z * math.sin(p)
    fwd = z * math.cos(p) - y * math.sin(p)
    height = cam_h - down
    mask = (z > 0.05) & (height > h_lo) & (height < h_hi) & (fwd < max_r)
    return fwd, mask


def cam_feature(depth, K, cam_h=0.15, pitch_deg=0.0, h_lo=0.03, h_hi=0.6, max_r=CAM_MAX, n=N_CAM):
    """(..., H, W) meters -> (..., n) in [0, 1]: nearest obstacle distance per image column
    (left -> right), 1 = no object. Like a 'virtual lidar' but also sees objects LOWER than the lidar."""
    fwd, mask = cam_obstacle_mask(depth, K, cam_h, pitch_deg, h_lo, h_hi, max_r)
    d = np.where(mask, fwd, max_r).min(axis=-2)                       # (..., W)
    W = d.shape[-1]
    d = d[..., :W - W % n].reshape(*d.shape[:-1], n, W // n).min(axis=-1)
    return (np.clip(d, 0.0, max_r) / max_r).astype(np.float32)


def detect_objects(depth, K, cam_h=0.15, pitch_deg=0.0, near=1.5, min_cols=2, **kw):
    """Split obstacles into individual OBJECTS (adjacent columns with an object closer than 'near' m).
    Returns list of dicts: dist (m), angle (deg, + = car's LEFT), width (m), box (u0, v0, u1, v1) on the small image."""
    fwd, mask = cam_obstacle_mask(depth, K, cam_h, pitch_deg, **kw)
    col = np.where(mask, fwd, np.inf).min(axis=0)
    occ = col < near
    fx, fy, cx, cy = [float(v) for v in K]
    objs, u = [], 0
    W = len(col)
    while u < W:
        if not occ[u]:
            u += 1
            continue
        u0 = u
        while u < W and occ[u] and abs(col[u] - col[max(u - 1, u0)]) < 0.12:
            u += 1
        u1 = u - 1
        if u1 - u0 + 1 >= min_cols:
            dist = float(col[u0:u1 + 1].min())
            band = mask[:, u0:u1 + 1] & (np.abs(fwd[:, u0:u1 + 1] - col[None, u0:u1 + 1]) < 0.08)
            rows = np.where(band.any(axis=1))[0]          # only points at the object's distance (drop wall behind)
            uc = 0.5 * (u0 + u1)
            seg = col[u0:u1 + 1]
            w_m = dist * (u1 - u0 + 1) / fx
            h_m = dist * (int(rows.max()) - int(rows.min()) + 1) / fy
            objs.append({'dist': dist,
                         'angle': math.degrees(math.atan2(cx - uc, fx)),
                         'width': w_m, 'height': h_m,
                         'box': (u0, int(rows.min()), u1, int(rows.max())),
                         'span': float(seg.max() - seg.min()),          # far-near spread (angled wall: large)
                         'edge': bool(u0 == 0 or u1 == W - 1),           # touches image edge
                         'slab': bool(h_m > 0.12 and h_m > 5.0 * w_m)})  # WALL piece: narrow but very tall
    return mark_walls(objs, col)


def estimate_floor(depth, K, max_r=2.5):
    """Auto-measure camera height (m) and tilt (deg, + = down) from FLOOR points ahead.
    Requires: 0.7-2.5 m ahead is empty floor (no objects). Returns (cam_h, pitch_deg, n_points) or None.
    Floor in camera frame satisfies: y = h / cos(p) - z * tan(p)."""
    fx, fy, cx, cy = [float(v) for v in K]
    H, W = depth.shape
    v = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    z = depth
    y = (v - cy) * z / fy
    m = (z > 0.5) & (z < max_r) & (v > cy + 1)
    m[:, :W // 6] = False                 # drop left/right edges (likely to hit walls)
    m[:, -W // 6:] = False
    if m.sum() < 30:
        return None
    zz, yy = z[m].astype(np.float64), y[m].astype(np.float64)
    for _ in range(3):                    # fit line y = A - B z, drop outliers (objects, walls)
        B_, A_ = np.polyfit(zz, yy, 1)
        r = np.abs(yy - (A_ + B_ * zz))
        keep = r < max(0.01, 2.5 * np.median(r))
        if keep.sum() < 30:
            return None
        zz, yy = zz[keep], yy[keep]
    B_, A_ = np.polyfit(zz, yy, 1)
    p = math.atan(-B_)
    return A_ * math.cos(p), math.degrees(p), int(len(zz))


def is_wall(o, span_max=0.15):
    """Object is a WALL (not a standalone obstacle): seen at an angle (distance spread > span_max m),
    touches image edge, or lies right next to another wall segment (mark_walls)."""
    return o.get('wall', False) or o.get('span', 0.0) > span_max or o.get('edge', False) or o.get('slab', False)


def mark_walls(objs, col, gap=3, dd=0.2, span_max=0.15, min_h_wall=0.2):
    """A segment RIGHT NEXT to a wall segment (<= gap columns apart, distance jump at the joint < dd m) is also wall
    (walls get split into segments by folds / dark lines). Propagate until nothing changes."""
    for o in objs:
        o['wall'] = bool(o.get('span', 0.0) > span_max or o.get('edge', False) or o.get('slab', False))
    changed = True
    while changed:
        changed = False
        for o in objs:
            if o['wall'] or o.get('height', 1.0) < min_h_wall:   # LOW object (can, box) by a wall is still an OBJECT
                continue
            a0, a1 = o['box'][0], o['box'][2]
            for w in objs:
                if not w['wall']:
                    continue
                b0, b1 = w['box'][0], w['box'][2]
                if 0 <= a0 - b1 <= gap and abs(col[a0] - col[b1]) < dd or \
                   0 <= b0 - a1 <= gap and abs(col[a1] - col[b0]) < dd:
                    o['wall'] = changed = True
                    break
    return objs


# ================================================================ COLOR IMAGE: obstacles on the FLOOR (no depth needed)
def _chroma(img):
    f = img.astype(np.float32) + 1.0
    s = f.sum(axis=-1, keepdims=True)
    return f[..., :2] / s, s[..., 0] / 3.0          # normalized (r, g), brightness


def floor_model(color, band=0.12):
    """FLOOR color taken from the bottom strip, image center (always floor when ~0.5 m ahead is clear)."""
    H, W = color.shape[:2]
    c, i = _chroma(color[int(H * (1 - band)):, W // 5: W - W // 5])
    return {'c': np.median(c.reshape(-1, 2), axis=0), 'i': float(np.median(i))}


def nonfloor_mask(color, fm, dc=0.035, ilo=0.55, ihi=1.7):
    """True = NOT floor (color differs from floor, or much darker / brighter than floor)."""
    c, i = _chroma(color)
    d = np.abs(c - fm['c']).max(axis=-1)
    r = i / max(fm['i'], 1.0)
    return (d > dc) | (r < ilo) | (r > ihi)


N_FC = 32                  # number of "object foot on floor by COLOR" columns used as network input
FC_W, FC_H = 128, 96       # color image size used (same as images stored in the dataset)


def rescale_K(K, src_wh, dst_wh):
    """(fx, fy, cx, cy) of image src_wh -> image dst_wh (same field of view)."""
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    fx, fy, cx, cy = [float(v) for v in K]
    return np.array([fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5], np.float32)


def floor_columns(color, K, cam_h=0.115, pitch_deg=0.0, fm=None, run=3):
    """Per image column: distance (m) to the FOOT of the first object on the floor (inf = none).
    Returns (col, foot, mask, fm)."""
    fx, fy, cx, cy = [float(v) for v in K]
    H, W = color.shape[:2]
    if fm is None:
        fm = floor_model(color)
    m = nonfloor_mask(color, fm)
    p = math.radians(pitch_deg)
    v = np.arange(H, dtype=np.float32)
    alpha = np.arctan((v - cy) / fy) + p
    dist_row = np.where(alpha > math.radians(1.0), cam_h / np.tan(np.maximum(alpha, 1e-3)), np.inf)
    nv = 0
    while nv < H and np.isfinite(dist_row[H - 1 - nv]):
        nv += 1
    foot = np.full(W, -1)
    if nv >= run:
        mm = m[H - nv:][::-1]
        r = mm[:nv - run + 1].copy()
        for k in range(1, run):
            r &= mm[k:nv - run + 1 + k]
        has = r.any(axis=0)
        foot = np.where(has, H - 1 - r.argmax(axis=0), -1)
    col = np.where(foot >= 0, dist_row[np.maximum(foot, 0)], np.inf)
    return col, foot, m, fm


def floor_color_feature(color, K, cam_h=0.115, pitch_deg=0.0, n=N_FC, max_r=CAM_MAX, **kw):
    """Color image (H, W, 3) -> (n,) in [0, 1]: distance to object foot on floor per column (left -> right), 1 = free.
    Floor color is re-learned for EACH image from the bottom strip (same in training and at runtime)."""
    col, _, _, _ = floor_columns(color, K, cam_h, pitch_deg, **kw)
    W = len(col)
    d = np.minimum(col, max_r)[:W - W % n].reshape(n, W // n).min(axis=1)
    return (d / max_r).astype(np.float32)


def floor_color_objects(color, K, cam_h=0.115, pitch_deg=0.0, fm=None, near=1.5, min_cols=4, run=3, min_h=0.02):
    """Find object FEET on the floor from the color image: scan each column bottom-up; >= 'run' consecutive
    non-floor points -> object foot. Distance = floor-plane geometry (camera at cam_h, tilted pitch_deg).
    Also sees low objects / objects depth cannot measure / CLOSE objects < 0.6 m (as long as they are in the image).
    Returns (objs, mask, fm). K = (fx, fy, cx, cy) of THIS color image."""
    fx, fy, cx, cy = [float(v) for v in K]
    H, W = color.shape[:2]
    col, foot, m, fm = floor_columns(color, K, cam_h, pitch_deg, fm, run)
    occ = col < near
    objs, u = [], 0
    while u < W:
        if not occ[u]:
            u += 1
            continue
        u0 = u
        while u < W and occ[u] and abs(col[u] - col[max(u - 1, u0)]) < 0.12:
            u += 1
        u1 = u - 1
        if u1 - u0 + 1 >= min_cols:
            vb = int(np.max(foot[u0:u1 + 1]))
            top = vb
            while top > 0 and m[top - 1, u0:u1 + 1].mean() > 0.5:   # climb up through the non-floor-colored part
                top -= 1
            seg = col[u0:u1 + 1]
            uc = 0.5 * (u0 + u1)
            dist = float(seg.min())
            h_m = dist * (vb - top + 1) / fy
            if h_m < min_h:                                # FLAT object (tape, stain, glare) -> drop
                continue
            w_m = dist * (u1 - u0 + 1) / fx
            objs.append({'dist': dist, 'angle': math.degrees(math.atan2(cx - uc, fx)),
                         'width': w_m, 'height': h_m, 'box': (u0, top, u1, vb),
                         'span': float(seg.max() - seg.min()), 'edge': bool(u0 == 0 or u1 == W - 1),
                         'slab': bool(h_m > 0.12 and h_m > 5.0 * w_m)})   # WALL piece: narrow but very tall
    return mark_walls(objs, col), m, fm


def in_walls(o, walls, margin=2.0):
    """Object (floor color) within the angle range of a known WALL (from depth) -> also a wall."""
    for w in walls:
        lo, hi = sorted((w['angle'] - 0.5 * math.degrees(w['width'] / max(w['dist'], 0.1)),
                         w['angle'] + 0.5 * math.degrees(w['width'] / max(w['dist'], 0.1))))
        if lo - margin <= o['angle'] <= hi + margin:
            return True
    return False
