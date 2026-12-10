#!/usr/bin/env python3
"""
eval_dodge.py - Evaluate networks PER OBSTACLE DODGE (left / right) on the val set.

Reuses exactly the train/val split of train.py (same seed), loads the trained .pt model,
finds obstacle dodges in the val episodes (obstacle < 0.45 m ahead), classifies each dodge as LEFT / RIGHT
by the car's lateral offset from route.npz, then compares the network's steering with the human's.

    python eval_dodge.py --data dataset_cam --route route.npz \
        --model runs_cam/image.pt:mlp:0 --model runs_cam/diff_image.pt:diffusion:0
"""
import argparse
import glob
import os

import numpy as np
import torch

import train as T
from policy_common import N_BINS, scan_feature

SMOOTH, V_SMOOTH, LOOK = 5, 10, 1.0      # MUST match the training command


def lateral(route, p):
    """Lateral offset (m) from the route: + = LEFT of the driving direction."""
    n = len(route)
    d = np.hypot(*(route - p[:2]).T)
    k = int(np.argmin(d))
    t = route[(k + 1) % n] - route[k - 1]
    t = t / np.linalg.norm(t)
    e = p[:2] - route[k]
    return t[0] * e[1] - t[1] * e[0]


def load_all(files, route, cam=None, fc=None):
    bank, eps = [], []
    for f in files:
        X, Y = T.load_episode(f, True, route, LOOK, 'cmd', SMOOTH, True, cam, bank, fc,
                              v_smooth=V_SMOOTH, chunk=1)
        d = np.load(f)
        sf = scan_feature(d['scan'])
        kept, j = [], 0                       # recover the original step index of each sample
        for x in X[:, :N_BINS]:
            while not np.array_equal(sf[j], x):
                j += 1
            kept.append(j)
            j += 1
        eps.append((f, X, Y[:, :2], np.array(kept)))
    return torch.tensor(np.concatenate(bank)), eps


def build(arch, n_in, dev):
    n_tab = n_in - 1
    if arch == 'diffusion':
        base = T.DiffusionPolicy(n_tab + 64, act_dim=16, K=100, steps=10)
    else:
        base = T.Policy(n_tab + 64, hidden=(128, 64))
    return T.VisionPolicy(base, T.ImgEncoder('mobilenet_v3_small', 64), None).to(dev)


def events(f, kept, route, front_deg=180.0, half=30.0, dist=0.45):
    """Dodges: continuous stretches with an obstacle close ahead (>= 3 steps), plus 0.5 s before / 1.5 s after."""
    d = np.load(f)
    s = np.minimum(d['scan'], 4.0)
    ang = d['angles_deg']
    fr = np.abs((ang - front_deg + 180.0) % 360.0 - 180.0) <= half
    near = s[:, fr].min(1) < dist
    L = np.array([lateral(route, p) for p in d['pose'].astype(float)])
    pos = {k: i for i, k in enumerate(kept)}          # original step -> sample index
    out, i, n = [], 0, len(near)
    while i < n:
        if not near[i]:
            i += 1
            continue
        j = i
        while j < n and near[j]:
            j += 1
        if j - i >= 3:
            a, b = max(0, i - 5), min(n, j + 15)
            side = L[a:b][np.argmax(np.abs(L[a:b]))]
            idx = [pos[k] for k in range(a, b) if k in pos]
            if len(idx) >= 5:
                lab = 'LEFT' if side > 0.08 else 'RIGHT' if side < -0.08 else 'MID'
                out.append((lab, np.array(idx)))
        i = j
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset_cam')
    ap.add_argument('--route', default='route.npz')
    ap.add_argument('--model', action='append', required=True, help='path.pt:arch:seed')
    ap.add_argument('--camera', action='store_true', help='model trained with --camera (depth)')
    ap.add_argument('--floor-color', action='store_true', help='model trained with --floor-color')
    ap.add_argument('--cam-h', type=float, default=0.15)
    ap.add_argument('--cam-pitch', type=float, default=0.0)
    ap.add_argument('--cam-hlo', type=float, default=0.03)
    ap.add_argument('--fc-pitch', type=float, default=None)
    ap.add_argument('--n-samples', type=int, default=16, help='diffusion: number of samples to average')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    files = sorted(glob.glob(os.path.join(a.data, '*.npz')))
    route = np.load(a.route)['xy'].astype(np.float64)
    cam = {'cam_h': a.cam_h, 'pitch_deg': a.cam_pitch, 'h_lo': a.cam_hlo} if a.camera else None
    fcp = a.cam_pitch if a.fc_pitch is None else a.fc_pitch
    fc = {'cam_h': a.cam_h, 'pitch_deg': fcp} if a.floor_color else None
    bank, eps = load_all(files, route, cam, fc)
    bank = bank.to(dev)
    rows = []
    for spec in a.model:
        path, arch, seed = spec.split(':')
        seed = int(seed)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(eps))
        val = sorted(idx[:max(1, int(round(len(eps) * 0.2)))].tolist())
        scale = np.load(os.path.splitext(path)[0] + '.npz')['scale']
        n_in = eps[0][1].shape[1]
        m = build(arch, n_in, dev)
        m.load_state_dict(torch.load(path, map_location=dev))
        m.bank = bank
        m.eval()
        modes = ['fixed z'] if arch != 'diffusion' else ['fixed z', 'random z (as on the car)',
                                                           f'mean of {a.n_samples} samples']
        for mode in modes:
            H, P, labs = [], [], []
            for k in val:
                f, X, Y, kept = eps[k]
                Xv = torch.tensor(X).to(dev)
                with torch.no_grad():
                    if arch != 'diffusion':
                        out = m(Xv)
                    elif mode.startswith('fixed z'):
                        z = torch.randn(1, 16, generator=torch.Generator().manual_seed(1)).to(dev)
                        out = m(Xv, z)
                    elif mode.startswith('random z'):
                        torch.manual_seed(0)
                        out = m(Xv)
                    else:
                        torch.manual_seed(0)
                        out = torch.stack([m(Xv) for _ in range(a.n_samples)]).mean(0)
                pred = out.cpu().numpy()[:, :2] * scale
                for lab, ii in events(f, kept, route):
                    H.append(Y[ii, 1])
                    P.append(pred[ii, 1])
                    labs.append(lab)
            labs = np.array(labs)
            name = f'{os.path.basename(path)[:-3]} [{mode}]'
            for side in ['LEFT', 'RIGHT']:
                sel = np.where(labs == side)[0]
                if len(sel) == 0:
                    continue
                h = np.concatenate([H[i] for i in sel])
                p = np.concatenate([P[i] for i in sel])
                hm = np.array([H[i].mean() for i in sel])
                pm = np.array([P[i].mean() for i in sel])
                rows.append((name, seed, side, len(sel), np.abs(h - p).mean(), T.r2(h, p),
                             np.corrcoef(hm, pm)[0, 1] if len(sel) > 2 else np.nan, hm.mean(), pm.mean()))
    print(f"\n{'model':48s} seed side    #  MAE w   R2 w    corr/dodge  avg w human  avg w net")
    for r in rows:
        print(f'{r[0]:48s} {r[1]:4d} {r[2]:4s} {r[3]:4d}  {r[4]:.4f}  {r[5]:+.3f}   {r[6]:+.3f}          '
              f'{r[7]:+.4f}      {r[8]:+.4f}')


if __name__ == '__main__':
    main()
