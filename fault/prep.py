"""Build the unconformity-flattened training stacks of the fault task branch.

    python -m fault.prep --data DIR --list all.txt --out prep_dir [--seed 0]

Input: one .npz per synthetic volume (all volumes with the same lateral size), with
    seis          (Z, X, Y) float32  amplitude
    top           (X, Y)    float32  unconformity, in samples from the first sample
    fault         (Z, X, Y) uint8    1 = strike-slip fault (target), 2 = other fault (ignored)
    echelon       (X, Y)    uint8    optional, 1 = boundary of an en echelon segment with vertical offset,
                                     2 = boundary of a segment without offset
    fault_ignore  (X, Y)    uint8    optional, map-view footprint ignored on all levels

Output in prep_dir: names.txt and memory-mapped arrays of shape (N, 70, X, Y):
    a.npy (amplitude, f16), i.npy (discontinuity, f16), v.npy (validity, u8), ya.npy (positive, u8), yb.npy (ignored, u8)

To mimic the limited data above the unconformity in the field, each volume is truncated at a random depth of
15-100 samples above its median unconformity depth before the attributes are computed (labels use the full volume;
levels without data are invalid and ignored in the loss).
"""
import argparse
import os
import time
import numpy as np

from .flatten import NL, features, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--list", required=True, help="all volumes (training and validation), one name per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.list, encoding="utf-8") as f:
        names = [ln.strip() for ln in f if ln.strip()]
    os.makedirs(args.out, exist_ok=True)
    path = lambda n: os.path.join(args.data, n if n.endswith(".npz") else n + ".npz")
    with np.load(path(names[0])) as d:
        _, nx, ny = d["seis"].shape
    shape = (len(names), NL, nx, ny)
    mm = {k: np.lib.format.open_memmap(os.path.join(args.out, f"{k}.npy"), "w+", dt, shape)
          for k, dt in (("a", np.float16), ("i", np.float16), ("v", np.uint8), ("ya", np.uint8), ("yb", np.uint8))}
    zcut = np.zeros(len(names), np.int16)
    for n, name in enumerate(names):
        t0 = time.time()
        d = np.load(path(name))
        sx = np.ascontiguousarray(d["seis"].transpose(1, 2, 0))          # (X, Y, Z)
        top = d["top"].astype(np.float32)
        assert sx.shape[:2] == (nx, ny), f"{name}: all volumes must have the same lateral size"
        rng = np.random.default_rng(args.seed * 100003 + n)
        zc = int(np.clip(np.median(top) - rng.uniform(15, 100), 0, max(0, top.min() - 12)))
        A, D, V = features(np.ascontiguousarray(sx[:, :, zc:]), top - zc)
        del sx
        fault = np.ascontiguousarray(d["fault"].transpose(1, 2, 0))
        ech = d["echelon"] if "echelon" in d.files else None
        ign = d["fault_ignore"] > 0 if "fault_ignore" in d.files else None
        ya, yb = labels(fault, top, ech, ign)
        mm["a"][n], mm["i"][n], mm["v"][n], mm["ya"][n], mm["yb"][n] = A, D, V, ya, yb
        zcut[n] = zc
        print(f"{name}: truncated at sample {zc}, positive {100 * ya.mean():.2f}%, ignored {100 * yb.mean():.2f}% "
              f"({time.time() - t0:.0f} s)", flush=True)
    for m in mm.values():
        m.flush()
    np.save(os.path.join(args.out, "zcut.npy"), zcut)
    with open(os.path.join(args.out, "names.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")


if __name__ == "__main__":
    main()
