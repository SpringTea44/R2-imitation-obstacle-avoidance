#!/usr/bin/env python3
"""
bench.py - Measure network inference time on the car (Pi 5), NO ROS needed, car does not need to run.

    cd /root/temp/training
    python3 bench.py                      # default policy.npz
    python3 bench.py policy_vis.npz       # network with image (needs policy_vis_img.onnx in the same dir)

Result: time per step (ms). 10 Hz = 100 ms/step -> total should be < 50 ms.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policy_common import N_BINS, policy_forward  # noqa: E402


def timeit(fn, n=30):
    fn()                                   # first call (warm-up) not counted
    t = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t) / n * 1000.0


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'policy.npz'
    if not os.path.isabs(path):
        path = os.path.join(HERE, path)
    if not os.path.exists(path):
        sys.exit(f'Not found: {path}. Did you copy the policy file over? (ls {HERE})')
    P = dict(np.load(path))
    arch = str(P['arch']) if 'arch' in P else 'mlp'
    has_img = 'img_enc' in P
    n_tab = int(P['n_in']) - (1 if has_img else 0)          # n_in at training time includes an extra image-index column
    n = n_tab + (int(P['img_dim']) if has_img else 0)
    print(f'Network: {os.path.basename(path)} | arch={arch} | input {n} values | '
          f'depth camera: {int(P["n_cam"]) if "n_cam" in P else 0} | color image: {has_img}')

    x = np.random.rand(1, n).astype(np.float32)
    z = np.random.randn(int(P['act_dim']) if 'act_dim' in P else 2).astype(np.float32)
    t_pol = timeit(lambda: policy_forward(P, x, z))
    print(f'  policy ({arch})      : {t_pol:6.1f} ms')
    total = t_pol

    if has_img:
        onnx = os.path.join(os.path.dirname(path), str(P['img_enc']))
        if not os.path.exists(onnx):
            sys.exit(f'Missing {onnx} -> copy the _img.onnx file into the SAME dir as {os.path.basename(path)}')
        h, w = [int(v) for v in P['img_hw']]
        img = np.random.rand(1, 3, h, w).astype(np.float32)
        try:
            import onnxruntime as ort
            s = ort.InferenceSession(onnx, providers=['CPUExecutionProvider'])
            run, how = (lambda: s.run(None, {'image': img})), 'onnxruntime'
        except ImportError:
            import cv2
            net = cv2.dnn.readNetFromONNX(onnx)
            run, how = (lambda: (net.setInput(img), net.forward())), 'OpenCV dnn'
        t_img = timeit(run)
        print(f'  image encoder ({how}): {t_img:6.1f} ms')
        total += t_img

    if 'n_cam' in P and int(P['n_cam']) > 0:
        from policy_common import cam_feature, detect_objects, shrink_depth
        d = np.random.uniform(0.3, 3.0, (480, 640)).astype(np.float32)
        K = np.array([71.25, 71.25, 39.5, 29.5], np.float32)
        t_cam = timeit(lambda: (lambda s_: (cam_feature(s_, K), detect_objects(s_, K)))(shrink_depth(d)))
        print(f'  depth camera + detect  : {t_cam:6.1f} ms')
        total += t_cam

    print(f'  TOTAL                  : {total:6.1f} ms / step  ->  '
          + ('OK (< 50 ms)' if total < 50 else 'SLOW: switch to --backbone mobilenet_v3_small / reduce CPU load'))


if __name__ == '__main__':
    main()
