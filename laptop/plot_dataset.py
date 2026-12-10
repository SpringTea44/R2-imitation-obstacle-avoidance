#!/usr/bin/env python3
"""
plot_dataset.py - Draw overview figures of the recorded driving data.

    python3 plot_dataset.py dataset_cam dataset_cam2 --out packages/figures

Writes:
    trajectories.png   all driven paths on the map + the route loop
    steering_speed.png distribution of steering commands and of driving speed
    episodes.png       steps per episode, split into left / straight / right steering
    sample_frame.png   what the car sees at one step: color image, depth image, lidar
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LEFT, RIGHT, STRAIGHT, INK, GRID = '#2E6FD8', '#D9822B', '#B8BDC3', '#2B2F33', '#E6E8EB'
TH = 0.02          # |steering| above this = turning (same threshold as check_dataset.py)
FRONT_DEG = 180.0  # lidar mounted rotated 180 deg


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#9AA0A6')
    ax.tick_params(colors='#555B61')


def load(dirs):
    eps = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, 'ep_*.npz'))):
            eps.append((os.path.basename(d.rstrip('/')), os.path.basename(f), np.load(f)))
    return eps


def trajectories(eps, route, out):
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (_, _, e) in enumerate(eps):
        p = e['pose'].astype(float).copy()
        jump = np.r_[False, np.hypot(*np.diff(p[:, :2], axis=0).T) > 0.3]   # localization jumps: do not draw
        p[jump] = np.nan
        ax.plot(p[:, 0], p[:, 1], color=STRAIGHT, lw=0.8, alpha=0.7, label='driven paths (54 episodes)' if i == 0 else None)
    if route is not None:
        r = np.vstack([route, route[:1]])
        ax.plot(r[:, 0], r[:, 1], color=INK, lw=2, label='route loop (route.npz)')
        ax.annotate('', xy=r[1], xytext=r[0], arrowprops=dict(arrowstyle='->', color=INK, lw=2))
    ax.set_aspect('equal')
    ax.set_xlabel('x on map (m)')
    ax.set_ylabel('y on map (m)')
    ax.set_title('Where the car was driven', loc='left', color=INK)
    ax.legend(frameon=False, loc='best')
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'trajectories.png'), dpi=130)
    plt.close(fig)


def steering_speed(eps, out):
    c = np.concatenate([e['cmd'] for _, _, e in eps])
    c = c[c[:, 0] > 0.05]
    s, v = c[:, 1], c[:, 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(-0.05, 0.05, 41)
    for lo, hi, col, lab in ((-1, -TH, RIGHT, 'right'), (-TH, TH, STRAIGHT, 'straight'), (TH, 1, LEFT, 'left')):
        m = (s >= lo) & (s < hi) if lo < 0 else (s > lo) & (s <= hi)
        a1.hist(s[m], bins=bins, color=col, rwidth=0.85, label=f'{lab}: {100 * m.mean():.1f}%')
    a1.set_xlabel('steering command (linear.y), positive = LEFT')
    a1.set_ylabel('steps')
    a1.set_title('Steering: almost no left turns', loc='left', color=INK)
    a1.legend(frameon=False)
    style(a1)
    a2.hist(v, bins=np.linspace(0, 0.8, 33), color=STRAIGHT, rwidth=0.85)
    a2.axvline(0.2, color=INK, lw=1.5, ls='--')
    a2.text(0.21, a2.get_ylim()[1] * 0.9, 'self-driving speed 0.2 m/s', color=INK)
    a2.axvline(v.mean(), color=RIGHT, lw=1.5)
    a2.text(v.mean() + 0.01, a2.get_ylim()[1] * 0.75, f'human mean {v.mean():.2f} m/s', color=INK)
    a2.set_xlabel('speed command (m/s)')
    a2.set_ylabel('steps')
    a2.set_title('Speed: human drove ~2.5x faster than the car', loc='left', color=INK)
    style(a2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'steering_speed.png'), dpi=130)
    plt.close(fig)


def episodes(eps, out):
    L, S, R, names, grp = [], [], [], [], []
    for g, n, e in eps:
        c = e['cmd']
        c = c[c[:, 0] > 0.05, 1]
        L.append((c > TH).sum())
        R.append((c < -TH).sum())
        S.append(len(c) - L[-1] - R[-1])
        names.append(n[3:-4])
        grp.append(g)
    x = np.arange(len(eps))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(x, R, color=RIGHT, width=0.8, label='right')
    ax.bar(x, S, bottom=R, color=STRAIGHT, width=0.8, label='straight')
    ax.bar(x, L, bottom=np.add(R, S), color=LEFT, width=0.8, label='left')
    # mark the boundary between data folders
    for i in range(1, len(grp)):
        if grp[i] != grp[i - 1]:
            ax.axvline(i - 0.5, color=INK, lw=1, ls='--')
            ax.text(i - 0.3, max(np.add(np.add(R, S), L)) * 0.95, grp[i], color=INK)
    ax.text(0, max(np.add(np.add(R, S), L)) * 0.95, grp[0], color=INK)
    ax.set_xticks(x[::4])
    ax.set_xticklabels([names[i] for i in x[::4]], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('moving steps (10 per second)')
    ax.set_title(f'{len(eps)} episodes, split by steering direction', loc='left', color=INK)
    ax.legend(frameon=False, ncol=3, loc='upper right', bbox_to_anchor=(1, 1.12))
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'episodes.png'), dpi=130)
    plt.close(fig)


def sample_frame(eps, out):
    # pick a step with something 0.4-0.6 m ahead while the driver is turning
    best = None
    ang = np.deg2rad(np.arange(360) - 179.5 - FRONT_DEG)
    front = np.abs(((np.arange(360) - 179.5 - FRONT_DEG + 180) % 360) - 180) < 20
    for g, n, e in eps:
        sc = np.where(np.isfinite(e['scan']) & (e['scan'] > 0.05), e['scan'], 12.0)
        fmin = sc[:, front].min(1)
        ok = (fmin > 0.4) & (fmin < 0.6) & (np.abs(e['cmd'][:, 1]) > TH)
        if ok.any():
            k = int(np.argmax(ok))
            best = (g, n, e, k, sc[k])
            if e['cmd'][k, 1] > 0:      # prefer a left dodge
                break
    if best is None:
        return
    g, n, e, k, sc = best
    fig = plt.figure(figsize=(13, 4.2))
    a1 = fig.add_subplot(1, 3, 1)
    a1.imshow(e['color'][k])
    a1.set_title('color image 128x96', loc='left', color=INK)
    a1.axis('off')
    a2 = fig.add_subplot(1, 3, 2)
    d = e['depth'][k].astype(float) / 1000
    d[d <= 0] = np.nan
    im = a2.imshow(d, cmap='Blues_r', vmin=0, vmax=3)
    a2.set_title('depth image 80x60', loc='left', color=INK)
    a2.axis('off')
    cb = fig.colorbar(im, ax=a2, fraction=0.035)
    cb.set_label('distance (m)')
    a3 = fig.add_subplot(1, 3, 3)
    m = sc < 3
    a3.scatter(sc[m] * np.cos(ang[m]), sc[m] * np.sin(ang[m]), s=6, color=INK, label='lidar points')
    a3.add_patch(plt.Rectangle((-0.12, -0.095), 0.24, 0.19, color=LEFT if e['cmd'][k, 1] > 0 else RIGHT, alpha=0.8,
                               label='car (0.19 m wide)'))
    a3.annotate('', xy=(0.4, 0), xytext=(0.12, 0), arrowprops=dict(arrowstyle='->', color=INK))
    a3.set_xlim(-1, 2.5)
    a3.set_ylim(-1.5, 1.5)
    a3.set_aspect('equal')
    a3.set_xlabel('forward (m)')
    a3.set_ylabel('left (m)')
    a3.set_title('lidar, top view (car at 0,0)', loc='left', color=INK)
    a3.legend(frameon=False, loc='lower right', fontsize=8)
    style(a3)
    side = 'LEFT' if e['cmd'][k, 1] > 0 else 'RIGHT'
    fig.suptitle(f'One recorded step ({g}/{n}, step {k}): what the car sees; the driver is steering {side}', x=0.01, ha='left',
                 color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'sample_frame.png'), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--route', default='route.npz')
    ap.add_argument('--out', default='figures')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    eps = load(a.dirs)
    route = np.load(a.route)['xy'] if os.path.exists(a.route) else None
    trajectories(eps, route, a.out)
    steering_speed(eps, a.out)
    episodes(eps, a.out)
    sample_frame(eps, a.out)
    print('Saved figures to', a.out)


if __name__ == '__main__':
    main()
