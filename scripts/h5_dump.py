import argparse
import os
import sys
import h5py
import numpy as np

def list_children(obj):
    return list(obj.keys())

def dump_dataset(out, full_path, ds):
    try:
        meta = f"shape={ds.shape}, dtype={ds.dtype}"
    except Exception:
        meta = "(unavailable)"
    header = f"[D] {full_path} ({meta})"
    print(header)
    out.write(header + "\n")
    try:
        data = ds[()]
        arr = np.asarray(data)
        np.set_printoptions(threshold=arr.size, edgeitems=arr.size, linewidth=120)
        s = np.array2string(arr)
        print(s)
        out.write(s + "\n")
    except Exception as e:
        msg = f"<failed to read: {e}>"
        print(msg)
        out.write(msg + "\n")

def walk_group(out, grp, prefix):
    children = list_children(grp)
    for name in children:
        obj = grp.get(name)
        full_path = f"{prefix}/{name}" if prefix else f"/{name}"
        if isinstance(obj, h5py.Group):
            line = f"[G] {full_path}"
            print(line)
            out.write(line + "\n")
            walk_group(out, obj, full_path)
        elif isinstance(obj, h5py.Dataset):
            dump_dataset(out, full_path, obj)
        else:
            line = f"[?] {full_path}"
            print(line)
            out.write(line + "\n")

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('h5file')
    parser.add_argument('-o', '--output', default=None)
    args = parser.parse_args(argv)

    if not os.path.isfile(args.h5file):
        print(f"Error: file not found {args.h5file}", file=sys.stderr)
        return 1

    out_path = args.output or (os.path.splitext(os.path.basename(args.h5file))[0] + '_dump.txt')
    try:
        with h5py.File(args.h5file, 'r') as f, open(out_path, 'w', encoding='utf-8') as out:
            root_line = "[G] /"
            print(root_line)
            out.write(root_line + "\n")
            walk_group(out, f, '')
    except OSError as e:
        print(f"Failed to open file: {e}", file=sys.stderr)
        return 2
    return 0

if __name__ == '__main__':
    sys.exit(main())

