#!/usr/bin/env python3
"""
offline_check.py - VERIFY an exported model (npz + _img.onnx) BEFORE letting the car drive.

Replays recorded episodes (dataset_cam/ep_*.npz) through EXACTLY the car's processing pipeline:
    lidar -> scan_feature, goal on the route (lookahead from the npz), [depth camera], [floor color],
    128x96 color image -> ONNX -> 64 features, policy_forward (numpy) + action chunk blending
then compares with how the HUMAN drove: R2, MAE, correct turn direction, near-obstacle parts separately.
Needs neither ROS nor PyTorch.

    python3 offline_check.py deploy_cam/policy_DIFFUSION_anh.npz --route deploy_cam/route.npz --data dataset_cam
    python3 offline_check.py deploy_cam/policy_MLP_anh.npz --route deploy_cam/route.npz --data dataset_cam --plot

Runs on the laptop and on the Pi (in docker, after copying the dataset + deploy_cam).
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def route_goal_xy(route, pose, lookahead):
    """Same as train.py: nearest point to the car + lookahead m in driving direction; None if > 1 m off the loop."""
    n = len(route)
    d = np.hypot(*(route - pose[:2]).T)
    k = int(np.argmin(d))
    if d[k] > 1.0:
        return None
    step = float(np.hypot(*(route[(k + 1) % n] - route[k])))
    ahead = int(round(lookahead / max(step, 1e-3)))
    tang = route[(k + 1) % n] - route[k - 1]
    fwd = math.cos(pose[2]) * tang[0] + math.sin(pose[2]) * tang[1]
    return route[(k + ahead) % n] if fwd >= 0 else route[(k - ahead) % n]


def load_encoder(path):
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        return (lambda img: s.run(None, {'image': img})[0]), 'onnxruntime'
    except ImportError:
        import cv2
        net = cv2.dnn.readNetFromONNX(path)

        def run(img):
            net.setInput(img)
            return net.forward()
        return run, 'OpenCV dnn'


def r2(y, p):
    if y.var() < 1e-8:                     # label almost constant -> R2 is meaningless
        return float('nan')
    return 1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    from policy_common import (N_BINS, MAX_R, cam_feature, floor_color_feature, goal_feature, policy_forward,
                               rescale_K, scan_feature, world_to_robot)
    ap = argparse.ArgumentParser()
    ap.add_argument('policy')
    ap.add_argument('--route', required=True)
    ap.add_argument('--data', default='dataset_cam')
    ap.add_argument('--chunk-m', type=float, default=0.3, help='same as policy_node chunk_m')
    ap.add_argument('--seed', type=int, default=0,
                    help='noise z for flow/diffusion (one z drawn per episode, like pressing Select)')
    ap.add_argument('--near', type=float, default=0.45, help='m: "near obstacle" threshold (lidar +/-30 deg ahead)')
    ap.add_argument('--plot', action='store_true', help='save figure kiem_tra_<policy>.png')
    ap.add_argument('--title', default=None, help='plot title (default: policy file name)')
    a = ap.parse_args()

    P = dict(np.load(a.policy))
    arch = str(P['arch']) if 'arch' in P else 'mlp'
    scale = P['scale'].astype(np.float32)
    la = float(P['lookahead']) if float(P.get('lookahead', -1)) > 0 else 1.0
    n_cam = int(P['n_cam']) if 'n_cam' in P else 0
    n_fc = int(P['n_fc']) if 'n_fc' in P else 0
    cam_cfg = {'cam_h': float(P.get('cam_h', 0.15)), 'pitch_deg': float(P.get('cam_pitch', 0.0)),
               'h_lo': float(P.get('cam_hlo', 0.03))}
    fc_pitch = float(P['fc_pitch']) if 'fc_pitch' in P else cam_cfg['pitch_deg']
    enc, how = None, ''
    if 'img_enc' in P:
        onnx_path = os.path.join(os.path.dirname(os.path.abspath(a.policy)), str(P['img_enc']))
        if not os.path.exists(onnx_path):
            sys.exit(f'Missing {onnx_path} (must be in the SAME folder, do NOT rename it)')
        enc, how = load_encoder(onnx_path)
    route = np.load(a.route)['xy'].astype(np.float64)
    gen = arch in ('flow', 'diffusion')
    A = int(P['act_dim']) if 'act_dim' in P else 2
    K = A // 2
    print(f'Network {os.path.basename(a.policy)}: arch={arch}, chunk={K}, lookahead={la}, scale={scale}, '
          f'depth={n_cam}, floor color={n_fc}, image={"yes (" + how + ")" if enc else "no"}')

    ctr = np.arange(N_BINS) * (360.0 / N_BINS) - 180.0 + 180.0 / N_BINS
    FR = np.abs((ctr - 180.0 + 180.0) % 360.0 - 180.0) <= 30.0          # lidar rotated 180: car front = 180 deg
    rng = np.random.default_rng(a.seed)
    files = sorted(glob.glob(os.path.join(a.data, 'ep_*.npz')))
    if not files:
        sys.exit(f'No ep_*.npz in {a.data}')
    allY, allP, allNear, t_used, rows = [], [], [], [], []
    for f in files:
        d = dict(np.load(f))          # load into RAM (np.load is lazy: d['color'][i] re-decompresses the whole array)
        if enc is not None and 'color' not in d:
            print(f'  skip {os.path.basename(f)}: no color image')
            continue
        if (n_cam or n_fc) and 'depth' not in d:
            print(f'  skip {os.path.basename(f)}: no depth camera')
            continue
        z = rng.standard_normal(A).astype(np.float32) if gen else None
        chunks = []
        Ys, Ps, Ns = [], [], []
        for i in range(len(d['t'])):
            v_h, w_h = d['cmd'][i]
            pose = d['pose'][i]
            if v_h <= 0.05 or np.isnan(pose).any():             # same as --fwd-only, needs a pose
                chunks = []
                continue
            g = route_goal_xy(route, pose.astype(np.float64), la)
            if g is None:
                chunks = []
                continue
            x = np.concatenate([scan_feature(d['scan'][i]), goal_feature(world_to_robot(pose, g))])
            if n_cam:
                x = np.concatenate([x, cam_feature(d['depth'][i].astype(np.float32) / 1000.0, d['cam_K'], **cam_cfg)])
            if n_fc:
                Kc = rescale_K(d['cam_K'], (80, 60), (128, 96))
                x = np.concatenate([x, floor_color_feature(d['color'][i], Kc, cam_cfg['cam_h'], fc_pitch, n=n_fc)])
            t0 = time.perf_counter()
            if enc is not None:
                img = (d['color'][i].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
                x = np.concatenate([x, np.asarray(enc(np.ascontiguousarray(img)))[0].astype(np.float32)])
            out = policy_forward(P, x[None, :].astype(np.float32), z)[0]
            if K > 1:                                             # blend action chunks like policy_node
                chunks = [(age + 1, c) for age, c in chunks if age + 1 < K]
                chunks.append((0, out.reshape(K, 2)))
                wts = np.array([math.exp(-a.chunk_m * age) for age, _ in chunks])
                out = (wts[:, None] * np.array([c[age] for age, c in chunks])).sum(0) / wts.sum()
            t_used.append(time.perf_counter() - t0)
            Ys.append((v_h, w_h))
            Ps.append(out[:2] * scale)
            Ns.append(d['scan'][i].reshape(N_BINS, -1).min(1)[FR].min() < a.near)
        if not Ys:
            continue
        Y, Pp, Nn = np.array(Ys), np.array(Ps), np.array(Ns)
        m = np.abs(Y[:, 1]) > 0.1 * scale[1]
        acc = (np.sign(Y[m, 1]) == np.sign(Pp[m, 1])).mean() * 100 if m.any() else float('nan')
        rows.append((os.path.basename(f), len(Y), r2(Y[:, 1], Pp[:, 1]), acc, Nn.mean() * 100))
        allY.append(Y)
        allP.append(Pp)
        allNear.append(Nn)
    Y, Pp, Nn = np.concatenate(allY), np.concatenate(allP), np.concatenate(allNear)

    print(f'\n{"episode":28s} {"steps":>5s} {"R2 w":>7s} {"turn dir":>10s} {"% near":>9s}')
    for r in rows:
        print(f'{r[0]:28s} {r[1]:5d} {r[2]:7.2f} {r[3]:9.0f}% {r[4]:8.0f}%')
    m = np.abs(Y[:, 1]) > 0.1 * scale[1]
    print('\n===== TOTAL (replayed EXACTLY as on the car) =====')
    print(f'steps: {len(Y)}, network+image time: {np.mean(t_used) * 1000:.1f} ms/step ({how or "no image"})')
    print(f'v   : MAE {np.abs(Pp[:, 0] - Y[:, 0]).mean():.3f} m/s | R2 {r2(Y[:, 0], Pp[:, 0]):.2f}')
    print(f'steer: MAE {np.abs(Pp[:, 1] - Y[:, 1]).mean() * 1000:.1f} deg | R2 {r2(Y[:, 1], Pp[:, 1]):.2f} | '
          f'correct turn direction {(np.sign(Y[m, 1]) == np.sign(Pp[m, 1])).mean() * 100:.1f}%')
    mm = Nn & m
    if Nn.sum() > 10:
        print(f'--- near obstacle (lidar < {a.near} m, {Nn.sum()} steps): R2 steer {r2(Y[Nn, 1], Pp[Nn, 1]):.2f}'
              + (f', turn dir OK {(np.sign(Y[mm, 1]) == np.sign(Pp[mm, 1])).mean() * 100:.1f}%' if mm.any() else ''))
    print('Note: this is RECORDED DATA (incl. episodes used for training) -> scores look better than reality.\n'
          '      For an unbiased check: record a few NEW episodes, keep them out of training, then rerun this.')
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n = min(800, len(Y))
        fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
        for k, (name, s_) in enumerate([('speed v (m/s)', 1.0), ('steering x1000 (+ = left)', 1000.0)]):
            ax[k].plot(Y[:n, k] * s_, label='human driver')
            ax[k].plot(Pp[:n, k] * s_, label='network (same pipeline as on the car)', alpha=0.8)
            ax[k].fill_between(np.arange(n), *ax[k].get_ylim(), where=Nn[:n], color='red', alpha=0.08, label='near obstacle (< 0.45 m)')
            ax[k].set_ylabel(name)
            ax[k].legend(loc='upper right')
        ax[1].set_xlabel('step (0.1 s)')
        ax[0].set_title(f'{a.title or os.path.basename(a.policy)} on {a.data}: human vs network (if these episodes were used for training, the match looks better than reality)', loc='left')
        out = f'kiem_tra_{os.path.splitext(os.path.basename(a.policy))[0]}.png'
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        print('Saved', out)


if __name__ == '__main__':
    main()
