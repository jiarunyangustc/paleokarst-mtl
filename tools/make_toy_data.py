"""Write a few random volumes in the input format of both task branches, to check that the training scripts run.

    python tools/make_toy_data.py --out toy --n 4

The volumes are noise with a flat unconformity, a box-shaped channel, a few spherical caves and one vertical fault
plane; they only exercise the code paths and carry no geological meaning.
"""
import argparse
import os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--shape", type=int, nargs=3, default=(250, 400, 400), help="Z X Y")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    Z, X, Y = args.shape
    rng = np.random.default_rng(0)
    names = []
    for n in range(args.n):
        top = np.full((X, Y), 60.0, np.float32) + rng.uniform(-3, 3)
        seis = rng.standard_normal((Z, X, Y)).astype(np.float32)
        label = np.zeros((Z, X, Y), np.uint8)
        x0 = rng.integers(40, X - 80)
        label[62:80, x0:x0 + 30, :] = 2                         # channel: one segment per trace below the unconformity
        zz, xx, yy = np.ogrid[:Z, :X, :Y]
        for _ in range(5):
            c = rng.integers((100, 20, 20), (Z - 20, X - 20, Y - 20))
            label[(zz - c[0]) ** 2 + (xx - c[1]) ** 2 + (yy - c[2]) ** 2 < 36] = 1
        fault = np.zeros((Z, X, Y), np.uint8)
        y0 = rng.integers(40, Y - 40)
        fault[40:200, :, y0] = 1                                # strike-slip fault plane
        echelon = np.zeros((X, Y), np.uint8)
        echelon[50:80, y0 + 10] = 1
        seis[fault > 0] *= 0.1
        name = f"toy_{n:03d}"
        np.savez(os.path.join(args.out, name + ".npz"), seis=seis, label=label, top=top, fault=fault, echelon=echelon,
                 hard_neg=np.zeros((X, Y), np.uint8) | np.isin(np.arange(Y), [y0 - 1, y0, y0 + 1])[None].astype(np.uint8))
        names.append(name)
    k = max(1, args.n // 4)
    for fn, part in (("all.txt", names), ("train.txt", names[k:]), ("valid.txt", names[:k])):
        with open(os.path.join(args.out, fn), "w") as f:
            f.write("\n".join(part) + "\n")


if __name__ == "__main__":
    main()
