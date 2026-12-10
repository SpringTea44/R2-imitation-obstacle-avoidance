#!/usr/bin/env python3
"""
check_dataset.py - Quick check of one (or more) data folders before training.

    python3 check_dataset.py dataset_cam
    python3 check_dataset.py dataset_cam dataset_cam2

Prints every episode: steps, mean speed, LEFT / RIGHT steering steps, % pose lost, camera present.
Then a total + WARNINGS if the data has problems (missing camera, few left dodges, driving too fast...).
"""
import glob
import os
import sys

import numpy as np

NEED = ['scan', 'pose', 'cmd', 'depth', 'color', 'cam_K']


def main():
    dirs = sys.argv[1:] or ['dataset_cam']
    tot_n = tot_l = tot_r = 0
    speeds, bad, n_ep = [], [], 0
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, 'ep_*.npz')))
        print(f'\n=== {d}: {len(files)} episodes')
        print(f'{"episode":28s} {"steps":>5s} {"v avg":>5s} {"left":>5s} {"right":>5s} {"pose lost":>10s}  camera')
        for f in files:
            e = np.load(f)
            miss = [k for k in NEED if k not in e]
            c = e['cmd']
            m = c[:, 0] > 0.05
            n_l, n_r = int((c[m, 1] > 0.02).sum()), int((c[m, 1] < -0.02).sum())
            nan = float(np.isnan(e['pose']).any(1).mean()) * 100 if 'pose' in e else 100.0
            v = float(c[m, 0].mean()) if m.any() else 0.0
            print(f'{os.path.basename(f):28s} {len(c):5d} {v:5.2f} {n_l:5d} {n_r:5d} {nan:9.0f}%  '
                  f'{"OK" if not miss else "MISSING " + ",".join(miss)}')
            n_ep += 1
            tot_n += int(m.sum())
            tot_l += n_l
            tot_r += n_r
            if m.any():
                speeds.append(v)
            if miss or nan > 20:
                bad.append(os.path.basename(f))
    if not n_ep:
        sys.exit('No ep_*.npz files found')
    print(f'\n=== TOTAL: {n_ep} episodes, {tot_n} moving steps ({tot_n / 10 / 60:.1f} min)')
    print(f'    steer LEFT {tot_l} steps ({100 * tot_l / max(tot_n, 1):.1f}%), steer RIGHT {tot_r} steps '
          f'({100 * tot_r / max(tot_n, 1):.1f}%), mean speed {np.mean(speeds):.2f} m/s')
    print('\nWARNINGS:')
    warn = False
    if bad:
        warn = True
        print(f'  - {len(bad)} episodes miss camera data / lose pose > 20% -> delete or re-record: {", ".join(bad[:5])}')
    if tot_l < 0.05 * tot_n:
        warn = True
        print(f'  - LEFT steering only {100 * tot_l / max(tot_n, 1):.1f}% -> the network will NOT learn to dodge left. '
              f'Record more LEFT dodges (put obstacles on the RIGHT side of the track).')
    if np.mean(speeds) > 0.3:
        warn = True
        print(f'  - Mean speed {np.mean(speeds):.2f} m/s, but the car drives itself at 0.2 m/s -> drive slower, ~0.2 m/s.')
    if n_ep < 20:
        warn = True
        print(f'  - Only {n_ep} episodes -> aim for >= 30 episodes.')
    if not warn:
        print('  (none)')


if __name__ == '__main__':
    main()
