#!/usr/bin/env python3
"""
package_results.py - Package one trained network (runs_cam/xxx.npz + xxx_img.onnx) into 2 CLEARLY NAMED files
to copy to the car. Also fixes the image-encoder file name stored INSIDE the .npz (renaming by hand breaks the car).

    python3 package_results.py runs_cam/v4_diff_s0.npz deploy_cam/policy_DIFFUSION_v4
    -> deploy_cam/policy_DIFFUSION_v4.npz + deploy_cam/policy_DIFFUSION_v4_img.onnx
"""
import os
import shutil
import sys

import numpy as np


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    if dst.endswith('.npz'):
        dst = dst[:-4]
    d = dict(np.load(src))
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    name = os.path.basename(dst)
    if 'img_enc' in d:
        onnx_src = os.path.join(os.path.dirname(os.path.abspath(src)), str(d['img_enc']))
        if not os.path.exists(onnx_src):
            sys.exit(f'Image encoder file missing: {onnx_src}')
        shutil.copy(onnx_src, dst + '_img.onnx')
        d['img_enc'] = np.array(name + '_img.onnx')
    np.savez(dst + '.npz', **d)
    print(f'Packaged: {dst}.npz' + (f' + {dst}_img.onnx' if 'img_enc' in d else ''))
    print(f'  arch={d.get("arch", "mlp")}, camera={int(d.get("n_cam", 0))}, floor color={int(d.get("n_fc", 0))}, '
          f'image={"yes" if "img_enc" in d else "no"}')
    print('Copy BOTH files into the same folder as policy_node.py on the car. Do NOT rename them.')


if __name__ == '__main__':
    main()
