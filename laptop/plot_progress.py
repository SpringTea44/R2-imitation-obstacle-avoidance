#!/usr/bin/env python3
"""
plot_progress.py - Plot loss curves (train / val) of training runs from their log files.

    python3 plot_progress.py                       # plot once -> runs_cam/progress.png
    python3 plot_progress.py --live                # open a window, auto-refresh every 5 s (Ctrl+C to quit)
    python3 plot_progress.py --glob 'runs_cam/full_*_s*.log'

One panel per network (loss scales differ, NO shared axis).
Color = seed, solid line = val, dashed line = train. Dot = best val epoch (*).
The log only prints every 10 epochs or when val improves -> points are unevenly spaced.
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import matplotlib

SEED_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
LINE = re.compile(r'^epoch\s+(\d+)\s+train\s+([\d.]+)\s+val\s+([\d.]+)(\s+\*)?')


def parse(path):
    ep, tr, va, best = [], [], [], []
    status = 'running'
    with open(path, errors='ignore') as f:
        for line in f:
            m = LINE.match(line)
            if m:
                ep.append(int(m[1]))
                tr.append(float(m[2]))
                va.append(float(m[3]))
                best.append(bool(m[4]))
            elif 'Early stop' in line or 'Dung som' in line:
                status = 'early stop'
            elif 'Saved' in line or 'Da luu' in line:
                status = 'DONE'
            elif 'OutOfMemory' in line or 'Traceback' in line:
                status = 'ERROR'
    return ep, tr, va, best, status


def draw(fig, pattern):
    files = sorted(glob.glob(pattern))
    groups = defaultdict(list)                     # network name -> [(seed, file)]
    for f in files:
        name = os.path.basename(f)[:-4]
        m = re.match(r'(.*)_s(\d+)$', name)
        groups[m[1] if m else name].append((int(m[2]) if m else 0, f))
    fig.clf()
    if not groups:
        fig.text(0.5, 0.5, f'No logs found: {pattern}', ha='center')
        return
    axes = fig.subplots(1, len(groups), squeeze=False)[0]
    for ax, (gname, runs) in zip(axes, sorted(groups.items())):
        for seed, f in sorted(runs):
            ep, tr, va, best, status = parse(f)
            c = SEED_COLORS[seed % len(SEED_COLORS)]
            if not ep:
                ax.plot([], [], color=c, lw=2, label=f'seed {seed} ({status}, no epochs yet)')
                continue
            ax.plot(ep, va, color=c, lw=2, label=f'seed {seed} val ({status}, ep {ep[-1]})')
            ax.plot(ep, tr, color=c, lw=1.2, ls='--', alpha=0.7)
            k = min(range(len(va)), key=va.__getitem__)
            ax.plot(ep[k], va[k], 'o', ms=8, color=c, mec='white', mew=2)
            ax.annotate(f'{va[k]:.4f}', (ep[k], va[k]), textcoords='offset points', xytext=(0, -14 - 11 * (seed % 3)),
                        ha='center', fontsize=8, color='#444')
        ax.plot([], [], color='#777', lw=1.2, ls='--', label='train (dashed)')
        ax.set_title(gname, fontsize=12, loc='left')
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.grid(True, color='#e6e6e6', lw=0.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='runs_cam/full_*_s*.log')
    ap.add_argument('--out', default='runs_cam/progress.png')
    ap.add_argument('--live', action='store_true')
    ap.add_argument('--every', type=float, default=5.0)
    a = ap.parse_args()
    if not a.live:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 5))
    if a.live:
        plt.ion()
        try:
            while plt.fignum_exists(fig.number):
                draw(fig, a.glob)
                plt.pause(a.every)
        except KeyboardInterrupt:
            pass
    draw(fig, a.glob)
    fig.savefig(a.out, dpi=90)
    print(f'Saved {a.out}')


if __name__ == '__main__':
    main()
