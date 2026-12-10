#!/usr/bin/env python3
"""
make_route.py - Build a looping "route" for the car to drive forever from 1 GOOD manual episode (one full lap).

    python3 make_route.py <episode.npz> [route.npz] [--reverse] [--step 0.1]

NO need to end exactly at the start point: just drive a bit past it (1.2-1.5 laps);
the script finds where the loop closes best and cuts out exactly 1 lap.
Takes the episode's (x, y) map poses, drops NaNs, resamples every 'step' m, treats it as a closed loop
(last point joins the first). policy_node.py reads route.npz and keeps placing the goal ahead of the car
on this loop -> the car drives forever without stopping.
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('episode')
    ap.add_argument('out', nargs='?', default='route.npz')
    ap.add_argument('--reverse', action='store_true', help='reverse driving direction')
    ap.add_argument('--step', type=float, default=0.1, help='spacing between points (m)')
    a = ap.parse_args()

    pose = np.load(a.episode)['pose']
    xy = pose[~np.isnan(pose).any(axis=1), :2].astype(np.float64)
    if len(xy) < 20:
        raise SystemExit('Episode has too few points with a pose (AMCL) -> pick another episode')
    if a.reverse:
        xy = xy[::-1]

    # Auto-find 1 closed lap: no need to end exactly at the start point.
    # Drive past the start (e.g. 1.2-1.5 laps) -> find the pair of points (i, j) >= 1 lap apart
    # that are closest together, cut out segment i..j.
    seg0 = np.hypot(*np.diff(xy, axis=0).T)
    s0 = np.concatenate([[0.0], np.cumsum(seg0)])
    gap = float(np.hypot(*(xy[-1] - xy[0])))
    if gap > 0.2 and len(xy) > 50:
        sub = xy[::2]
        ss = s0[::2]
        best = (gap, 0, len(xy) - 1)
        min_len = 0.6 * s0[-1] if s0[-1] < 2 * 3.0 else 3.0
        for i in range(len(sub)):
            far = np.nonzero(ss - ss[i] >= max(min_len, 2.0))[0]
            if not len(far):
                break
            d = np.hypot(*(sub[far] - sub[i]).T)
            k = int(np.argmin(d))
            if d[k] < best[0]:
                best = (float(d[k]), 2 * i, 2 * int(far[k]))
        if best[0] < gap:
            gap, i0, j0 = best
            print(f'Auto-cut 1 lap: point {i0} -> {j0} (dropped {i0} leading, {len(xy) - 1 - j0} trailing points)')
            xy = xy[i0:j0 + 1]
    closed = np.vstack([xy, xy[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    si = np.arange(0.0, total, a.step)
    route = np.stack([np.interp(si, s, closed[:, 0]), np.interp(si, s, closed[:, 1])], axis=1)

    np.savez(a.out, xy=route.astype(np.float32), step=a.step)
    print(f'Saved {a.out}: {len(route)} points, perimeter {total:.2f} m')
    print(f'Start-end gap: {gap:.2f} m', '(OK)' if gap < 0.5 else
          '-> LARGE: episode is not a full lap, the car will cut straight across this gap!')


if __name__ == '__main__':
    main()
