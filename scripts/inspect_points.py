#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
import h5py

def read_meta(g):
    meta = {}
    for k in g.keys():
        v = np.array(g[k])
        meta[k] = v.tolist() if v.ndim > 0 else float(v) if v.dtype.kind in ('f') else int(v) if v.dtype.kind in ('i','u') else v.item()
    for k, v in g.attrs.items():
        meta[k] = v if not isinstance(v, bytes) else v.decode('utf-8')
    return meta

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path', type=str, default='/mnt/d/Glue_test_2/1e402617-fa0e-432d-93c8-3d3bc64c7685/record/raw_joints.h5')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    if not os.path.isfile(args.path):
        print(f"File not found: {args.path}", file=sys.stderr)
        sys.exit(1)

    with h5py.File(args.path, 'r') as f:
        g_points = f['points']['eef']
        xyz = np.array(g_points['xyz'])
        rpy = np.array(g_points['rpy'])
        pos = np.array(g_points['position'])
        g_meta = f['meta'] if 'meta' in f else None

        print('Meta:')
        if g_meta is not None:
            meta = read_meta(g_meta)
            for k in sorted(meta.keys()):
                print(f"  {k}: {meta[k]}")
        else:
            print('  (none)')

        print('Datasets:')
        print(f"  xyz shape={xyz.shape}, dtype={xyz.dtype}")
        print(f"  rpy shape={rpy.shape}, dtype={rpy.dtype}")
        print(f"  position shape={pos.shape}, dtype={pos.dtype}")

        n = pos.shape[0]
        k = max(1, min(args.k, n))
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(n, size=k, replace=False)
        print('Random samples:')
        for i in idx:
            print(f"  index={i}")
            print(f"    xyz: {xyz[i].tolist()}")
            print(f"    rpy: {rpy[i].tolist()}")
            print(f"    position: {pos[i].tolist()}")

if __name__ == '__main__':
    main()