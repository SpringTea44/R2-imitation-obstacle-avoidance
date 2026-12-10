#!/usr/bin/env python3
"""
plot_training.py - Figures of one training run from its log.

    python3 plot_training.py runs_cam/v3_diff_s1.log --out results

Writes:
    loss_curves.png   train / val loss per epoch, best-val epoch marked
    metrics.png       validation metrics vs targets: correct turn direction (all / near obstacle), steering R2
"""
import argparse
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, GRID, MAIN, MUTED = '#2B2F33', '#E6E8EB', '#2E6FD8', '#9AA0A6'


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors='#555B61')


def parse(path):
    # accepts both the English log and older Vietnamese logs (e.g. the published train.log)
    s = open(path, errors='ignore').read()
    ep = np.array([[int(a), float(b), float(c)] for a, b, c in
                   re.findall(r'epoch\s+(\d+)\s+train ([\d.]+)\s+val ([\d.]+)', s)])
    g = lambda p: (lambda m: float(m.group(1)) if m else np.nan)(re.search(p, s))
    return dict(
        epochs=ep,
        n_ep=g(r'(\d+) episodes?, \d+ (?:samples|mau)'), n_samp=g(r'\d+ episodes?, (\d+) (?:samples|mau)'),
        stop=g(r'(?:Early stop at|Dung som o) epoch (\d+)'),
        r2w=g(r'w \(rad/s\) : MAE [\d.]+ \| R2 ([-\d.]+)'),
        turn=g(r'(?:Correct turn direction \(left/right\) when the human turns|Dung huong re \(trai/phai\) khi nguoi co re): ([\d.]+)%'),
        turn_near=g(r'(?:OBSTACLE/WALL NEAR|CO VAT/TUONG GAN).*?(?:correct turn direction|dung huong re) ([\d.]+)%'),
        r2w_near=g(r'(?:OBSTACLE/WALL NEAR|CO VAT/TUONG GAN).*?R2 w ([-\d.]+)'))


def loss_curves(r, name, out):
    e = r['epochs']
    k = int(np.argmin(e[:, 2]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(e[:, 0], e[:, 1], color=MUTED, lw=1.5, ls='--', label='train loss')
    ax.plot(e[:, 0], e[:, 2], color=MAIN, lw=2, label='val loss (data not used for training)')
    ax.scatter([e[k, 0]], [e[k, 2]], s=60, color=MAIN, edgecolor='white', zorder=3)
    ax.annotate(f'best val {e[k, 2]:.4f} @ epoch {int(e[k, 0])}\n(this checkpoint is kept)', (e[k, 0], e[k, 2]),
                xytext=(-10, 40), textcoords='offset points', ha='right', color=INK, fontsize=9,
                arrowprops=dict(arrowstyle='-', color=MUTED))
    ax.set_yscale('log')
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss, log scale (lower = better)')
    ax.set_title(f'{name}: training curve ({int(r["n_ep"])} episodes, {int(r["n_samp"])} samples, '
                 f'early stop at epoch {int(r["stop"])})', loc='left', color=INK, fontsize=10)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'loss_curves.png'), dpi=130)
    plt.close(fig)


def metrics(r, name, out):
    rows = [('Correct turn direction (%)', r['turn'], 100, 95, '{:.1f}%'),
            ('Correct turn direction near obstacle (%)', r['turn_near'], 100, 95, '{:.1f}%'),
            ('Steering R2, all steps (1 = same as human)', r['r2w'], 1, 0.5, '{:.2f}'),
            ('Steering R2, near obstacle', r['r2w_near'], 1, 0.5, '{:.2f}')]
    fig, axs = plt.subplots(len(rows), 1, figsize=(8, 4.2))
    for ax, (lab, v, mx, tgt, fmt) in zip(axs, rows):
        ax.barh([0], [mx], color=GRID, height=0.55)
        ax.barh([0], [v], color=MAIN if v >= tgt else '#D9822B', height=0.55)
        ax.axvline(tgt, color=INK, ls='--', lw=1)
        ax.text(v + mx * 0.01, 0, fmt.format(v), va='center', color=INK, fontsize=10, fontweight='bold')
        ax.text(tgt, 0.42, f' target {fmt.format(tgt)}', color=INK, fontsize=8, va='bottom')
        ax.set_xlim(0, mx * 1.1)
        ax.set_yticks([])
        ax.set_title(lab, loc='left', color=INK, fontsize=9.5)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color(MUTED)
        ax.tick_params(colors='#555B61', labelsize=8)
    fig.suptitle(f'{name}: results on validation data', x=0.01, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'metrics.png'), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', nargs='?', default='runs_cam/v3_diff_s1.log')
    ap.add_argument('--name', default=None, help='title, default = log file name')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = parse(a.log)
    name = a.name or os.path.basename(a.log)[:-4]
    loss_curves(r, name, a.out)
    metrics(r, name, a.out)
    print('Saved figures to', a.out)


if __name__ == '__main__':
    main()
