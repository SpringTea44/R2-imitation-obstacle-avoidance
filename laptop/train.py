#!/usr/bin/env python3
"""
train.py - Train a "lidar (+ goal) -> drive command (v, w)" network from data_recorder.py data.
Runs on the LAPTOP (needs PyTorch). Output: policy.npz -> copy it to the robot.

    pip install torch numpy matplotlib
    python3 train.py --data dataset                # with goal (needs pose in the map)
    python3 train.py --data dataset --no-goal      # lidar only (pure obstacle avoidance)
    python3 train.py --data dataset --route route.npz   # GOAL = point on the loop (same as real driving)

--route (recommended for racing + obstacle avoidance mode): the training goal = the point on the loop
'lookahead' m ahead of the car, EXACTLY as when policy_node runs. When there is an obstacle on the loop,
the goal stays BEHIND the obstacle while the label is the human steering around it -> the network learns
"goal straight ahead but obstacle in the way -> go around". (A goal 2 s later always points where the human
already dodged -> the network cannot learn this.)

Pipeline: load episodes -> build features -> split train/val BY EPISODE ->
left/right mirror augmentation -> train MLP -> evaluate -> export numpy.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn as nn

from policy_common import (GOAL_H, N_BINS, N_CAM, N_FC, FC_W, FC_H, cam_feature, floor_color_feature, rescale_K, goal_feature, mlp_forward, policy_forward,
                           scan_feature, world_to_robot)


# ---------------------------------------------------------------- 1. Load data
def route_goal_xy(route, pose, lookahead):
    """Goal on the loop, same as policy_node: nearest point to the car + lookahead m in the driving direction.
    Returns None if the car is > 1 m from the loop."""
    n = len(route)
    d = np.hypot(*(route - pose[:2]).T)
    k = int(np.argmin(d))
    if d[k] > 1.0:
        return None
    step = float(np.hypot(*(route[(k + 1) % n] - route[k])))
    ahead = int(round(lookahead / max(step, 1e-3)))
    tang = route[(k + 1) % n] - route[k - 1]
    fwd = np.cos(pose[2]) * tang[0] + np.sin(pose[2]) * tang[1]
    return route[(k + ahead) % n] if fwd >= 0 else route[(k - ahead) % n]   # driving against the loop direction


def load_episode(path, use_goal, route=None, lookahead=0.6, w_from='cmd', smooth=1, fwd_only=False, cam=None,
                 img_bank=None, fc=None, v_smooth=1, chunk=1):
    d = np.load(path)
    if fc is not None and ('color' not in d.files or d['color'].shape[1:3] != (FC_H, FC_W)):
        print(f'  skip {os.path.basename(path)}: no {FC_W}x{FC_H} color image for --floor-color')
        return None
    if img_bank is not None and ('color' not in d.files or d['color'].shape[1:3] != IMG_HW):
        print(f'  skip {os.path.basename(path)}: no {IMG_HW[1]}x{IMG_HW[0]} color image '
              f'(re-record with the new recorder)')
        return None
    if cam is not None and 'depth' not in d.files:
        print(f'  skip {os.path.basename(path)}: no camera image (record with use_camera:=true)')
        return None
    kept = []
    t, scan, pose, cmd = d['t'], d['scan'], d['pose'], d['cmd'].copy()
    if v_smooth > 1:                       # smooth the SPEED label (keyboard / gamepad only gives 0 <-> v_max)
        k = np.ones(v_smooth) / v_smooth
        pad = np.pad(cmd[:, 0], (v_smooth // 2, v_smooth - 1 - v_smooth // 2), mode='edge')
        cmd[:, 0] = np.convolve(pad, k, mode='valid')
    keep = np.ones(len(t), bool)
    if fwd_only:                           # drop REVERSING and fully stopped parts (v ~ 0, after smoothing if any)
        keep = cmd[:, 0] > 0.05
    if w_from == 'odom':
        cmd[:, 1] = d['odom'][:, 1]        # label w = REAL yaw rate (EKF + IMU) instead of the gamepad command
    if smooth > 1:                         # smooth the steering label (jerky / on-off gamepad)
        k = np.ones(smooth) / smooth
        pad = np.pad(cmd[:, 1], (smooth // 2, smooth - 1 - smooth // 2), mode='edge')
        cmd[:, 1] = np.convolve(pad, k, mode='valid')
    feats, labels = [], []
    for i in range(len(t)):
        if not keep[i]:
            continue
        x = scan_feature(scan[i])
        if use_goal:
            if np.isnan(pose[i]).any():
                continue
            if route is not None:
                gxy = route_goal_xy(route, pose[i], lookahead)
                if gxy is not None:
                    x = np.concatenate([x, goal_feature(world_to_robot(pose[i], gxy))])
                    feats.append(x)
                    labels.append(cmd[i])
                    kept.append(i)
                    continue          # far from the loop -> use the 2 s-later goal below
            # Hindsight goal: goal = where the robot actually got to GOAL_H seconds later
            j = int(np.searchsorted(t, t[i] + GOAL_H))
            j = min(j, len(t) - 1)
            if j == i or np.isnan(pose[j]).any():
                continue
            g = goal_feature(world_to_robot(pose[i], pose[j][:2]))
            x = np.concatenate([x, g])
        feats.append(x)
        labels.append(cmd[i])
        kept.append(i)
    if not feats:
        return None
    X = np.array(feats, np.float32)
    if cam is not None:          # [lidar 90 | goal 2 | camera N_CAM]
        dep = d['depth'][kept].astype(np.float32) / 1000.0
        X = np.concatenate([X, cam_feature(dep, d['cam_K'], **cam)], axis=1)
    if fc is not None:           # [... | obstacle blocking by FLOOR COLOR N_FC]
        Kc = rescale_K(d['cam_K'], (80, 60), (FC_W, FC_H))
        F = np.stack([floor_color_feature(c, Kc, **fc) for c in d['color'][kept]])
        X = np.concatenate([X, F], axis=1)
    if img_bank is not None:     # last column = image index in the image bank (negative = mirrored image)
        base = sum(len(b) for b in img_bank)
        img_bank.append(d['color'][kept])
        X = np.concatenate([X, (base + np.arange(len(kept), dtype=np.float32))[:, None]], axis=1)
    return X, make_chunks(np.array(labels, np.float32), chunk, np.array(kept))


def mirror(X, Y, use_goal, n_cam=0, has_img=False, n_fc=0):
    """Left/right mirror: reverse the angle bins, flip the sign of w and goal y, reverse the camera columns."""
    Xm = X.copy()
    Xm[:, :N_BINS] = X[:, N_BINS - 1::-1]
    e = X.shape[1] - (1 if has_img else 0)          # [... | depth n_cam | floor color n_fc | (image index)]
    if n_fc:
        Xm[:, e - n_fc:e] = X[:, e - n_fc:e][:, ::-1]
        e -= n_fc
    if n_cam:
        Xm[:, e - n_cam:e] = X[:, e - n_cam:e][:, ::-1]
    if has_img:
        Xm[:, -1] = -X[:, -1] - 1                     # horizontally flipped image
    if use_goal:
        Xm[:, N_BINS + 1] *= -1
    Ym = Y.copy()
    Ym[:, 1::2] *= -1
    return Xm, Ym


# ---------------------------------------------------------------- 2. Networks
class Policy(nn.Module):
    def __init__(self, n_in, hidden=(128, 64), dropout=0.1):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 2), nn.Tanh()]      # output (v, w) normalized to [-1, 1]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNNPolicy(nn.Module):
    """Lidar 90 bins -> circular Conv1d (16, 32 channels) -> concat goal -> MLP (128) -> (v, w)."""
    def __init__(self, n_in, n_bins=N_BINS, ch=(16, 32), k=5, pools=(2, 3), hidden=(128,), dropout=0.1):
        super().__init__()
        self.n_bins, self.pools = n_bins, pools
        convs, prev, L = [], 1, n_bins
        for c, ps in zip(ch, pools):
            convs.append(nn.Conv1d(prev, c, k, padding=k // 2, padding_mode='circular'))
            prev, L = c, L // ps
        self.convs = nn.ModuleList(convs)
        layers, prev = [], prev * L + (n_in - n_bins)
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 2), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        h = x[:, None, :self.n_bins]
        for conv, ps in zip(self.convs, self.pools):
            h = nn.functional.max_pool1d(torch.relu(conv(h)), ps)
        return self.net(torch.cat([h.flatten(1), x[:, self.n_bins:]], dim=1))


class TFBlock(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.h, self.drop = heads, nn.Dropout(dropout)

    def forward(self, x):
        N, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        sh = lambda t: t.view(N, T, self.h, D // self.h).transpose(1, 2)
        att = torch.softmax(sh(q) @ sh(k).transpose(-1, -2) / (D // self.h) ** 0.5, dim=-1)
        o = (att @ sh(v)).transpose(1, 2).reshape(N, T, D)
        x = x + self.drop(self.o(o))
        return x + self.drop(self.f2(torch.relu(self.f1(self.n2(x)))))


class ACTPolicy(nn.Module):
    """Transformer + action chunking (simplified ACT, no CVAE).
    Lidar 90 bins -> 15 patches x 6 bins -> tokens; + goal token + CLS -> encoder -> K steps of (v, w)."""
    def __init__(self, n_in, chunk=10, n_bins=N_BINS, patch=6, d=64, heads=4, layers=2, ff=128,
                 hidden=(128,), dropout=0.1):
        super().__init__()
        self.n_bins, self.patch, self.heads, self.chunk = n_bins, patch, heads, chunk
        self.n_goal = n_in - n_bins
        self.cls = nn.Parameter(torch.zeros(d))
        self.Ep = nn.Linear(patch, d)
        self.Eg = nn.Linear(max(self.n_goal, 1), d)
        self.pos = nn.Parameter(torch.randn(1 + n_bins // patch + (self.n_goal > 0), d) * 0.02)
        self.blocks = nn.ModuleList([TFBlock(d, heads, ff, dropout) for _ in range(layers)])
        self.nF = nn.LayerNorm(d)
        mlp, prev = [], d
        for h in hidden:
            mlp += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        mlp += [nn.Linear(prev, 2 * chunk), nn.Tanh()]
        self.net = nn.Sequential(*mlp)

    def forward(self, x):
        N = len(x)
        tok = [self.cls.expand(N, 1, -1), self.Ep(x[:, :self.n_bins].reshape(N, -1, self.patch))]
        if self.n_goal > 0:
            tok.append(self.Eg(x[:, self.n_bins:])[:, None, :])
        h = torch.cat(tok, dim=1) + self.pos[None]
        for b in self.blocks:
            h = b(h)
        return self.net(self.nF(h[:, 0]))

    def export(self):
        P = {'n_bins': self.n_bins, 'patch': self.patch, 'n_tf': len(self.blocks), 'heads': self.heads,
             'chunk': self.chunk, 'cls': self.cls, 'Ep': self.Ep.weight, 'ep': self.Ep.bias,
             'Eg': self.Eg.weight, 'eg': self.Eg.bias, 'pos': self.pos, 'gF': self.nF.weight, 'bF': self.nF.bias}
        for i, b in enumerate(self.blocks):
            P.update({f'L{i}g1': b.n1.weight, f'L{i}b1': b.n1.bias, f'L{i}g2': b.n2.weight, f'L{i}b2': b.n2.bias,
                      f'L{i}Wqkv': b.qkv.weight, f'L{i}bqkv': b.qkv.bias, f'L{i}Wo': b.o.weight, f'L{i}bo': b.o.bias,
                      f'L{i}W1': b.f1.weight, f'L{i}c1': b.f1.bias, f'L{i}W2': b.f2.weight, f'L{i}c2': b.f2.bias})
        return {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k, v in P.items()}


class FlowPolicy(nn.Module):
    """Flow Matching policy.
    Observation (lidar 90 bins -> circular Conv1d 16/32 channels; + goal) -> 128 features.
    Velocity network v(a_t, t, obs): MLP 256-256 -> A (A = 2 x number of action steps).
    Train: a_t = (1 - t) z + t a,  target v = a - z  (z ~ N(0, I), t ~ U(0, 1)).
    Run: Euler integration over 'steps' steps from z -> action."""
    def __init__(self, n_in, act_dim=2, n_bins=N_BINS, ch=(16, 32), k=5, pools=(2, 3),
                 d_obs=128, hidden=(256, 256), steps=5, n_freq=8):
        super().__init__()
        self.n_bins, self.pools, self.act_dim, self.steps, self.n_freq = n_bins, pools, act_dim, steps, n_freq
        convs, prev, L = [], 1, n_bins
        for c, ps in zip(ch, pools):
            convs.append(nn.Conv1d(prev, c, k, padding=k // 2, padding_mode='circular'))
            prev, L = c, L // ps
        self.convs = nn.ModuleList(convs)
        self.obs = nn.Linear(prev * L + (n_in - n_bins), d_obs)
        layers, prev = [], d_obs + act_dim + 2 * n_freq
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, act_dim)]
        self.net = nn.Sequential(*layers)
        self.register_buffer('freq', torch.exp(torch.linspace(0.0, float(np.log(100.0)), n_freq)))

    def encode(self, x):
        h = x[:, None, :self.n_bins]
        for conv, ps in zip(self.convs, self.pools):
            h = nn.functional.max_pool1d(torch.relu(conv(h)), ps)
        return torch.relu(self.obs(torch.cat([h.flatten(1), x[:, self.n_bins:]], dim=1)))

    def vel(self, obs, a, t):
        ang = t[:, None] * self.freq[None, :]
        return self.net(torch.cat([obs, a, torch.sin(ang), torch.cos(ang)], dim=1))

    def fm_loss(self, x, y, gen=None):
        """Per-sample Flow Matching loss (N,)."""
        z = torch.randn(y.shape, device=y.device, generator=gen)
        t = torch.rand(len(y), device=y.device, generator=gen)
        a_t = (1 - t[:, None]) * z + t[:, None] * y
        return ((self.vel(self.encode(x), a_t, t) - (y - z)) ** 2).mean(dim=1)

    def forward(self, x, z=None):
        """Sample an action (fixed z -> deterministic)."""
        obs = self.encode(x)
        a = torch.randn(len(x), self.act_dim, device=x.device) if z is None else z.expand(len(x), -1).clone()
        for k in range(self.steps):
            a = a + self.vel(obs, a, torch.full((len(x),), k / self.steps, device=x.device)) / self.steps
        return a.clamp(-1, 1)


class DiffusionPolicy(FlowPolicy):
    """Diffusion Policy (Chi et al., RSS 2023 / IJRR 2024), MLP head (DPPO also uses an MLP).
    Observation -> features (1D-CNN lidar + goal [+ camera, + image]); network eps(a_k, k, obs) predicts NOISE.
    Train: DDPM, K = 100 steps, cosine noise schedule; loss = ||eps_pred - eps||^2.
    Run: DDIM with 'steps' steps (default 10), deterministic (eta = 0)."""
    def __init__(self, n_in, act_dim=2, K=100, steps=10, **kw):
        super().__init__(n_in, act_dim=act_dim, steps=steps, **kw)
        self.K = K
        s_ = 0.008                                           # cosine schedule (Nichol & Dhariwal 2021)
        t = np.linspace(0, K, K + 1) / K
        f = np.cos((t + s_) / (1 + s_) * np.pi / 2) ** 2
        beta = np.clip(1 - f[1:] / f[:-1], 0, 0.999)
        self.register_buffer('alpha_bar', torch.tensor(np.cumprod(1 - beta), dtype=torch.float32))

    def fm_loss(self, x, y, gen=None):
        """Per-sample DDPM loss (N,) (name kept as 'fm_loss' to share the training loop)."""
        eps = torch.randn(y.shape, device=y.device, generator=gen)
        k = torch.randint(0, self.K, (len(y),), device=y.device, generator=gen)
        ab = self.alpha_bar[k][:, None]
        a_k = ab.sqrt() * y + (1 - ab).sqrt() * eps
        return ((self.vel(self.encode(x), a_k, k.float() / self.K) - eps) ** 2).mean(dim=1)

    def forward(self, x, z=None):
        obs = self.encode(x)
        N = len(x)
        a = torch.randn(N, self.act_dim, device=x.device) if z is None else z.expand(N, -1).clone()
        ts = np.round(np.linspace(self.K - 1, 0, self.steps)).astype(int)
        for i, k in enumerate(ts):
            eps = self.vel(obs, a, torch.full((N,), k / self.K, device=x.device))
            ab_k = self.alpha_bar[k]
            ab_p = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            x0 = ((a - (1 - ab_k).sqrt() * eps) / ab_k.sqrt()).clamp(-1, 1)
            a = ab_p.sqrt() * x0 + (1 - ab_p).sqrt() * eps
        return a.clamp(-1, 1)


# ---------------------------------------------------------------- Image: pretrained network (torchvision)
IMG_HW = (96, 128)          # color image stored in the dataset (640x480 / 5)


class ImgEncoder(nn.Module):
    """Image (N, 3, 96, 128) in [0, 1] -> features (N, d).
    ImageNet backbone (MobileNetV3-Small or ResNet-18, as in Diffusion Policy / ACT)
    -> 3x4 feature map (KEEPS left/right position) -> 1x1 conv (32) -> Linear d."""
    def __init__(self, backbone='mobilenet_v3_small', d=64):
        super().__init__()
        import torchvision
        ctor = getattr(torchvision.models, backbone)
        try:
            net = ctor(weights='DEFAULT')
            print(f'Loaded ImageNet weights for {backbone}')
        except Exception as e:
            print(f'!!! Could not load ImageNet weights ({e.__class__.__name__}) -> {backbone} randomly initialized')
            net = ctor(weights=None)
        if backbone.startswith('mobilenet'):
            self.backbone, c = net.features, 576
        else:
            self.backbone, c = nn.Sequential(*list(net.children())[:-2]), 512
        h, w = IMG_HW[0] // 32, IMG_HW[1] // 32
        self.head = nn.Sequential(nn.Conv2d(c, 32, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * h * w, d), nn.ReLU())
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img):
        return self.head(self.backbone((img - self.mean) / self.std))

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():          # little data -> keep the ImageNet BatchNorm frozen
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def export_onnx(self, path):
        self.eval()
        dummy = torch.rand(1, 3, *IMG_HW)
        import inspect
        kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(self, dummy, path, input_names=['image'], output_names=['feat'],
                          opset_version=13, dynamic_axes={'image': {0: 'n'}, 'feat': {0: 'n'}}, **kw)


class VisionPolicy(nn.Module):
    """Wraps any policy: x = [... | image index] -> [... | image features] -> policy."""
    def __init__(self, base, enc, bank):
        super().__init__()
        self.base, self.enc = base, enc
        self.bank = bank            # (M, H, W, 3) uint8 on the GPU (not saved to .pt)

    def raw_images(self, idx):
        idx = idx.to(self.bank.device)
        flip = idx < 0
        k = torch.where(flip, -idx - 1, idx).long()
        img = self.bank[k].permute(0, 3, 1, 2).float() / 255.0
        img = torch.where(flip[:, None, None, None], img.flip(-1), img)
        return img.cpu() if not self.training else img

    def images(self, idx):
        img = self.raw_images(idx).to(idx.device)
        if self.training:           # augmentation: image shift + brightness/contrast
            dy, dx = np.random.randint(-4, 5), np.random.randint(-6, 7)
            img = torch.roll(img, (dy, dx), dims=(2, 3))
            n = len(img)
            c = torch.empty(n, 1, 1, 1, device=img.device).uniform_(0.75, 1.25)
            b = torch.empty(n, 1, 1, 1, device=img.device).uniform_(-0.1, 0.1)
            img = ((img - 0.5) * c + 0.5 + b).clamp(0, 1)
        return img

    def cat_feats(self, x):
        return torch.cat([x[:, :-1], self.enc(self.images(x[:, -1]))], dim=1)

    def forward(self, x, z=None):
        xx = self.cat_feats(x)
        return self.base(xx) if z is None else self.base(xx, z)

    def fm_loss(self, x, y, gen=None):
        return self.base.fm_loss(self.cat_feats(x), y, gen)


def make_chunks(Y, K, kept=None):
    """(n, 2) -> (n, 2K): actions t, t+1, ..., t+K-1. The chunk STOPS (repeats the last valid step) at the end
    of the episode or at a dropped step (pose NaN, v ~ 0...) -> no jumps in time."""
    if K <= 1:
        return Y
    n = len(Y)
    kept = np.arange(n) if kept is None else np.asarray(kept)
    p = np.arange(n)
    q = np.empty((n, K), int)
    q[:, 0] = p
    ok = np.ones(n, bool)
    for k in range(1, K):
        c = np.minimum(p + k, n - 1)
        ok &= (c == p + k) & (kept[c] - kept[p] == k)
        q[:, k] = np.where(ok, c, q[:, k - 1])
    return Y[q].reshape(n, 2 * K)


def r2(y, p):
    return 1.0 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--no-goal', action='store_true')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--min-epochs', type=int, default=-1,
                    help='no early stopping before this epoch (default: 80 for flow/diffusion, 0 for other networks)')
    ap.add_argument('--arch', default='mlp', choices=['mlp', 'cnn', 'act', 'flow', 'diffusion'],
                    help='mlp: MLP 92-128-64-2 (old) | cnn: Conv1d on lidar + goal | act: Transformer + action chunking'
                         ' | flow: Flow Matching | diffusion: Diffusion Policy (DDPM/DDIM)')
    ap.add_argument('--camera', action='store_true',
                    help='add depth camera input (needs data recorded with use_camera:=true)')
    ap.add_argument('--cam-h', type=float, default=0.15, help='m: camera height above the floor (MEASURE with a ruler)')
    ap.add_argument('--cam-pitch', type=float, default=0.0, help='deg: how far the camera is tilted down')
    ap.add_argument('--cam-hlo', type=float, default=0.03,
                    help='m: points lower than this = floor (dropped); same as h_lo of cam_detect')
    ap.add_argument('--floor-color', action='store_true',
                    help='add 32 values: obstacles on the floor by COLOR '
                         '(sees LOW objects / objects depth cannot measure)')
    ap.add_argument('--fc-pitch', type=float, default=None,
                    help='deg: pitch for FLOOR COLOR (default = --cam-pitch); take it from the cam_detect SUGGESTION')
    ap.add_argument('--image', action='store_true',
                    help='add the COLOR IMAGE through a pretrained ImageNet network (fine-tuned), '
                         'export the encoder to ONNX')
    ap.add_argument('--backbone', default='mobilenet_v3_small', choices=['mobilenet_v3_small', 'resnet18'],
                    help='image network from torchvision (ImageNet). resnet18 = as in Diffusion Policy, heavier')
    ap.add_argument('--img-dim', type=int, default=64, help='number of image features fed to the policy')
    ap.add_argument('--flow-steps', type=int, default=5, help='flow: number of Euler integration steps at run time')
    ap.add_argument('--ddim-steps', type=int, default=10, help='diffusion: number of DDIM denoising steps at run time')
    ap.add_argument('--diff-K', type=int, default=100, help='diffusion: number of DDPM noise steps during training')
    ap.add_argument('--chunk', type=int, default=0,
                    help='act/flow: action steps predicted per call (act default 10; flow should be 1)')
    ap.add_argument('--hidden', default='128,64', help='MLP hidden layer sizes, e.g. 256,128,64')
    ap.add_argument('--out', default='policy.npz')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto', help='auto | cuda | cpu')
    ap.add_argument('--w-clip', type=float, default=0.0,
                    help='clip the steering label to +/- this value (e.g. 1.8 = servo at full lock); 0 = no clipping')
    ap.add_argument('--obs-weight', '--near-weight', dest='obs_weight', type=float, default=1.0,
                    help='weight multiplier for samples WITH AN OBSTACLE close ahead (e.g. 4); 1 = off')
    ap.add_argument('--front_deg', '--front-deg', dest='front_deg', type=float, default=180.0,
                    help='lidar angle of the car front (R2: lidar rotated 180 deg)')
    ap.add_argument('--obs-dist', '--near-dist', dest='obs_dist', type=float, default=0.45,
                    help='m: anything closer than this within +/-obs-half deg ahead = obstacle sample '
                         '(narrow track: wall ~0.54 m)')
    ap.add_argument('--obs-half', type=float, default=30.0,
                    help='deg: half-angle of the front zone checked for obstacles')
    ap.add_argument('--fwd-only', action='store_true',
                    help='only keep steps where the car drives FORWARD (drop reversing and throttle release)')
    ap.add_argument('--smooth', type=int, default=1,
                    help='smooth the steering label over N steps (e.g. 5 = 0.5 s); 1 = off')
    ap.add_argument('--v-smooth', type=int, default=1,
                    help='smooth the SPEED label over N steps (e.g. 10 = 1 s); 1 = off')
    ap.add_argument('--w-from', default='cmd', choices=['cmd', 'odom'],
                    help='w label: cmd = gamepad command angular.z, odom = measured real yaw rate')
    ap.add_argument('--route', default='', help='route.npz -> goal = point on the loop (same as when driving)')
    ap.add_argument('--lookahead', type=float, default=1.0,
                    help='m, MUST match the route in use (1.0); saved to policy.npz')
    a = ap.parse_args()
    use_goal = not a.no_goal
    torch.manual_seed(a.seed)
    if a.device == 'auto':
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        dev = torch.device(a.device)
    print(f'Training device: {dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev.type == 'cuda' else
          '  (no GPU found -> CPU; check: python3 -c "import torch; print(torch.cuda.is_available())")'))
    rng = np.random.default_rng(a.seed)

    # --- load each episode
    files = sorted(glob.glob(os.path.join(a.data, '*.npz')))
    route = np.load(a.route)['xy'].astype(np.float64) if (a.route and use_goal) else None
    if route is not None:
        print(f'Goal = point on the loop {a.route}, {a.lookahead} m ahead of the car')
    cam = {'cam_h': a.cam_h, 'pitch_deg': a.cam_pitch, 'h_lo': a.cam_hlo} if a.camera else None
    n_cam = N_CAM if a.camera else 0
    fc_pitch = a.cam_pitch if a.fc_pitch is None else a.fc_pitch
    fc = {'cam_h': a.cam_h, 'pitch_deg': fc_pitch} if a.floor_color else None
    n_fc = N_FC if a.floor_color else 0
    if fc:
        print(f'FLOOR COLOR: adding {N_FC} values (obstacles by floor color), '
              f'camera height {a.cam_h} m, fc_pitch {fc_pitch} deg')
    if cam:
        print(f'CAMERA: adding {N_CAM} values (obstacles per image column), '
              f'camera height {a.cam_h} m, pitch {a.cam_pitch} deg')
    K = ((a.chunk or 10) if a.arch == 'act' else (a.chunk or 1) if a.arch == 'flow'
         else (a.chunk or 8) if a.arch == 'diffusion' else 1)
    if K > 1:
        print(f'Action chunking: each sample predicts {K} action steps ({K * 0.1:.1f} s)')
    img_bank = [] if a.image else None
    eps = [(f, load_episode(f, use_goal, route, a.lookahead, a.w_from, a.smooth, a.fwd_only, cam, img_bank, fc,
                            v_smooth=a.v_smooth, chunk=K))
           for f in files]
    eps = [(f, e) for f, e in eps if e is not None]
    if not eps:
        raise SystemExit('No valid data (missing .npz files or pose = NaN; try --no-goal)')
    print(f'{len(eps)} episodes, {sum(len(e[0]) for _, e in eps)} samples, goal={use_goal}')

    # --- split train/val BY EPISODE (avoids near-duplicate samples leaking into val -> inflated scores)
    if len(eps) >= 3:
        idx = rng.permutation(len(eps))
        n_val = max(1, int(round(len(eps) * a.val_frac)))
        val_ids = set(idx[:n_val].tolist())
        tr = [e for k, (_, e) in enumerate(eps) if k not in val_ids]
        va = [e for k, (_, e) in enumerate(eps) if k in val_ids]
    else:   # few episodes: use the last 20% of each episode as val
        tr, va = [], []
        for _, (X, Y) in eps:
            c = int(len(X) * (1 - a.val_frac))
            tr.append((X[:c], Y[:c]))
            va.append((X[c:], Y[c:]))
        print('WARNING: < 3 episodes -> val = last 20% of each episode. Record more episodes.')
    Xtr, Ytr = np.concatenate([e[0] for e in tr]), np.concatenate([e[1] for e in tr])
    Xva, Yva = np.concatenate([e[0] for e in va]), np.concatenate([e[1] for e in va])

    if a.w_clip > 0:                       # servo at full lock -> anything larger is meaningless
        for arr in (Ytr, Yva):
            arr[:, 1::2] = np.clip(arr[:, 1::2], -a.w_clip, a.w_clip)
        print(f'Clipped steering label to +/-{a.w_clip}')
    # --- normalize labels by the max speed in the training data
    v_max = float(max(np.abs(Ytr[:, 0]).max(), 1e-3))
    w_max = float(max(np.abs(Ytr[:, 1]).max(), 1e-3))
    scale = np.array([v_max, w_max], np.float32)
    if w_max < 0.005:                      # linear.y at full lock = 0.045 -> the old 0.05 threshold misfired
        print('\n!!! w_max ~ 0: the STEERING label in the data is always 0 -> the network CANNOT learn to steer.\n'
              '    Check: ros2 topic echo /cmd_vel while steering and see which field changes.\n'
              '    Workaround: add --w-from odom (use the real yaw rate measured by the IMU).\n')

    # --- augmentation: left/right mirror (training set only)
    Xm, Ym = mirror(Xtr, Ytr, use_goal, n_cam, a.image, n_fc)
    Xtr, Ytr = np.concatenate([Xtr, Xm]), np.concatenate([Ytr, Ym])
    print(f'train {len(Xtr)} samples (incl. mirrored), val {len(Xva)} samples, '
          f'v_max={v_max:.2f} m/s, w_max={w_max:.2f} rad/s, {Xtr.shape[1]} inputs')

    from policy_common import MAX_R
    ctr = np.arange(N_BINS) * (360.0 / N_BINS) - 180.0 + 180.0 / N_BINS   # bin centers (lidar angle)
    FR = np.abs((ctr - a.front_deg + 180.0) % 360.0 - 180.0) <= a.obs_half      # +/-obs_half deg in front of the CAR
    near_tr = Xtr[:, :N_BINS][:, FR].min(axis=1) * MAX_R < a.obs_dist
    wts = np.where(near_tr, a.obs_weight, 1.0).astype(np.float32)
    print(f'Samples with obstacle/wall close ahead (< {a.obs_dist} m, +/-{a.obs_half:.0f} deg): '
          f'{near_tr.mean() * 100:.0f}% of train set, '
          f'weight x{a.obs_weight}')
    if near_tr.mean() > 0.6:
        print('!!! Over 60% of samples count as "near obstacle" -> --obs-weight has almost no effect; lower --obs-dist')
    Wt = torch.tensor(wts).to(dev)
    scaleK = np.tile(scale, K)
    Xt, Yt = torch.tensor(Xtr).to(dev), torch.tensor(np.clip(Ytr / scaleK, -1, 1)).to(dev)
    Xv, Yv = torch.tensor(Xva).to(dev), torch.tensor(np.clip(Yva / scaleK, -1, 1)).to(dev)
    Yva = Yva[:, :2]                       # evaluation: first action step only

    # --- train
    hidden = tuple(int(v) for v in a.hidden.split(','))
    if a.arch == 'cnn':
        model = CNNPolicy(Xt.shape[1]).to(dev)
    elif a.arch == 'act':
        model = ACTPolicy(Xt.shape[1], chunk=K).to(dev)
    elif a.arch == 'flow':
        model = FlowPolicy(Xt.shape[1], act_dim=2 * K, steps=a.flow_steps).to(dev)
    elif a.arch == 'diffusion':
        model = DiffusionPolicy(Xt.shape[1], act_dim=2 * K, K=a.diff_K, steps=a.ddim_steps).to(dev)
    else:
        model = Policy(Xt.shape[1], hidden=hidden).to(dev)
    if a.image:
        bank = torch.tensor(np.concatenate(img_bank)).to(dev)            # (M, 96, 128, 3) uint8
        print(f'COLOR IMAGE: {len(bank)} images {IMG_HW[1]}x{IMG_HW[0]}, '
              f'backbone {a.backbone} (ImageNet) -> {a.img_dim} features')
        base = model
        n_tab = Xt.shape[1] - 1
        if a.arch == 'cnn':
            base = CNNPolicy(n_tab + a.img_dim)
        elif a.arch == 'act':
            base = ACTPolicy(n_tab + a.img_dim, chunk=K)
        elif a.arch == 'flow':
            base = FlowPolicy(n_tab + a.img_dim, act_dim=2 * K, steps=a.flow_steps)
        elif a.arch == 'diffusion':
            base = DiffusionPolicy(n_tab + a.img_dim, act_dim=2 * K, K=a.diff_K, steps=a.ddim_steps)
        else:
            base = Policy(n_tab + a.img_dim, hidden=hidden)
        model = VisionPolicy(base, ImgEncoder(a.backbone, a.img_dim), bank).to(dev)
        print(f'Network + image: {sum(p_.numel() for p_ in model.parameters())} parameters')
    is_flow = a.arch in ('flow', 'diffusion')      # generative networks: own loss, need noise z when sampling
    z_eval = torch.randn(1, 2 * K, generator=torch.Generator().manual_seed(1)).to(dev)
    print(f'Network: {a.arch}, {sum(p_.numel() for p_ in model.parameters())} parameters')
    if a.image:      # pretrained backbone -> lower lr (fine-tune), normal lr for the rest
        bb = list(model.enc.backbone.parameters())
        ids = {id(q) for q in bb}
        rest = [q for q in model.parameters() if id(q) not in ids]
        opt = torch.optim.AdamW([{'params': bb, 'lr': a.lr * 0.1}, {'params': rest, 'lr': a.lr}], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best, best_state, bad, hist = 1e9, None, 0, []
    min_ep = a.min_epochs if a.min_epochs >= 0 else (80 if is_flow else 0)
    ema = None
    if is_flow:                    # Diffusion Policy uses EMA weights: evaluate + save the EMA copy (more stable)
        import copy
        bank_ = getattr(model, 'bank', None)          # do not duplicate the image bank on the GPU
        if bank_ is not None:
            model.bank = None
        ema = copy.deepcopy(model)
        if bank_ is not None:
            model.bank = ema.bank = bank_
        for q in ema.parameters():
            q.requires_grad_(False)
    evm = ema if ema is not None else model
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        tot = 0.0
        for k in range(0, len(Xt), a.batch):
            b = perm[k:k + a.batch]
            if is_flow:
                per = model.fm_loss(Xt[b], Yt[b])
            elif a.arch == 'act':                         # original ACT uses L1 (suits on/off labels)
                per = (model(Xt[b]) - Yt[b]).abs().mean(dim=1)
            else:
                per = ((model(Xt[b]) - Yt[b]) ** 2).mean(dim=1)
            loss = (per * Wt[b]).sum() / Wt[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for qe, qm in zip(ema.parameters(), model.parameters()):
                        qe.mul_(0.995).add_(qm.detach(), alpha=0.005)
            tot += loss.item() * len(b)
        model.eval()
        evm.eval()
        with torch.no_grad():
            # val = MSE of the DRIVE COMMAND (same scale for all networks); generative: sample with fixed z, EMA weights
            vl = loss_fn(evm(Xv, z_eval) if is_flow else evm(Xv), Yv).item()
        hist.append((tot / len(Xt), vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in evm.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0 or bad == 0:
            print(f'epoch {ep:3d}  train {hist[-1][0]:.4f}  val {vl:.4f}' + ('  *' if bad == 0 else ''))
        if bad >= a.patience and ep >= min_ep:
            print(f'Early stop at epoch {ep} (val did not improve for {a.patience} epochs)')
            break
    model.load_state_dict(best_state)

    # --- evaluation
    model.eval()
    with torch.no_grad():
        P = (model(Xv, z_eval) if is_flow else model(Xv)).cpu().numpy()[:, :2] * scale
    print('\n===== VALIDATION RESULTS =====')
    for k, name in enumerate(['v (m/s)', 'w (rad/s)']):
        mae = np.abs(P[:, k] - Yva[:, k]).mean()
        print(f'{name:10s}: MAE {mae:.3f} | R2 {r2(Yva[:, k], P[:, k]):.3f}  '
              f'(R2=1 perfect, 0 = same as predicting the mean)')
    turn_true, turn_pred = np.sign(Yva[:, 1]), np.sign(P[:, 1])
    m = np.abs(Yva[:, 1]) > 0.1 * w_max
    if m.any():
        print(f'Correct turn direction (left/right) when the human turns: '
              f'{(turn_true[m] == turn_pred[m]).mean() * 100:.1f}%')
    near_va = Xva[:, :N_BINS][:, FR].min(axis=1) * MAX_R < a.obs_dist
    if near_va.sum() > 10:
        mm = near_va & m
        print(f'--- Only steps with an OBSTACLE/WALL NEAR (< {a.obs_dist} m, {near_va.sum()} steps): '
              f'R2 w {r2(Yva[near_va, 1], P[near_va, 1]):.3f}'
              + (f', correct turn direction {(turn_true[mm] == turn_pred[mm]).mean() * 100:.1f}%' if mm.any() else ''))

    # --- export numpy for the robot
    model = model.cpu()
    full = model
    if a.image:
        model = full.base
        onnx_path = os.path.splitext(a.out)[0] + '_img.onnx'
        full.enc.export_onnx(onnx_path)
        print(f'Exported image encoder -> {onnx_path} (copy it to the car in the SAME folder as {a.out})')
    lin = [m_ for m_ in model.net if isinstance(m_, nn.Linear)]
    sf = set()
    for f in files:
        dd = np.load(f)
        sf.add(str(dd['steer_field']) if 'steer_field' in dd.files else 'angular.z')
    steer_field = 'angular.z' if a.w_from == 'odom' else (sf.pop() if len(sf) == 1 else 'angular.z')
    if len(sf) > 1:
        print(f'!!! Data mixes several steering command types {sf} -> use --w-from odom or split the data')
    print(f'On the car, the steering command will be sent to: {steer_field}')
    params = {'n_layers': len(lin), 'scale': scale, 'use_goal': use_goal, 'n_in': Xt.shape[1],
              'steer_field': steer_field,
              'lookahead': a.lookahead if route is not None else -1.0}
    for i, l in enumerate(lin):
        params[f'W{i}'] = l.weight.detach().numpy()
        params[f'b{i}'] = l.bias.detach().numpy()
    params['arch'] = a.arch
    params.update({'n_cam': n_cam, 'n_fc': n_fc, 'cam_h': a.cam_h, 'cam_pitch': a.cam_pitch, 'cam_hlo': a.cam_hlo,
                   'fc_pitch': fc_pitch})
    if a.image:
        params.update({'img_enc': os.path.basename(onnx_path), 'img_dim': a.img_dim, 'img_hw': np.array(IMG_HW)})
    if a.arch == 'cnn':
        params['n_bins'] = model.n_bins
        params['pools'] = np.array(model.pools)
        for i, c in enumerate(model.convs):
            params[f'C{i}'] = c.weight.detach().numpy()
            params[f'c{i}'] = c.bias.detach().numpy()
    if a.arch == 'act':
        params.update(model.export())
    if is_flow:
        params.update({'n_bins': model.n_bins, 'pools': np.array(model.pools), 'act_dim': model.act_dim,
                       'steps': model.steps, 'Fo_W': model.obs.weight.detach().numpy(),
                       'Fo_b': model.obs.bias.detach().numpy()})
        if a.arch == 'diffusion':
            params['alpha_bar'] = model.alpha_bar.cpu().numpy()
        for i, c in enumerate(model.convs):
            params[f'C{i}'] = c.weight.detach().numpy()
            params[f'c{i}'] = c.bias.detach().numpy()
    np.savez(a.out, **params)
    xc = Xva[:50]
    if a.image:
        with torch.no_grad():
            xc = full.cat_feats(torch.tensor(xc)).numpy()
        try:
            import onnxruntime as ort
            fo = ort.InferenceSession(onnx_path).run(None, {'image': full.raw_images(torch.tensor(Xva[:50, -1])).numpy()})[0]
            print(f'ONNX encoder check: max difference {np.abs(fo - xc[:, -a.img_dim:]).max():.2e}')
        except ImportError:
            print('(onnxruntime not installed on the laptop -> skipping ONNX check: pip install onnxruntime)')
    chk = policy_forward(dict(np.load(a.out)), xc, z_eval.cpu().numpy()[0] if is_flow else None)[:, :2] * scale
    print(f'\nSaved {a.out} | max difference numpy vs torch: {np.abs(chk - P[:50]).max():.2e}')
    torch.save(full.state_dict(), os.path.splitext(a.out)[0] + '.pt')

    # --- plots
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        h = np.array(hist)
        ax[0].plot(h[:, 0], label='train')
        ax[0].plot(h[:, 1], label='val')
        ax[0].set_title(('Loss: train = ' + ('FM/DDPM' if is_flow else 'L1' if a.arch == 'act' else 'MSE')
                         + ', val = MSE of drive command (normalized)'))
        ax[0].set_xlabel('epoch')
        ax[0].legend()
        n = min(600, len(Yva))
        for k, name in enumerate(['v (m/s)', 'w (rad/s)']):
            ax[k + 1].plot(Yva[:n, k], label='human driver')
            ax[k + 1].plot(P[:n, k], label='network prediction', alpha=0.8)
            ax[k + 1].set_title(f'{name} on val')
            ax[k + 1].set_xlabel('step (0.1 s)')
            ax[k + 1].legend()
        fig.tight_layout()
        fig.savefig('train_result.png', dpi=110)
        print('Saved train_result.png')
    except ImportError:
        pass


if __name__ == '__main__':
    main()