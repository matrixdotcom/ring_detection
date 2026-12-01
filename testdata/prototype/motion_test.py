"""Simulated hand motion: move a ground-truth frame along a known path (sideways sweep with a
twist, ~450 px/s at its fastest, with motion blur and sensor noise), run a RingTracker on it frame
by frame at 30 fps and compare the ring centre with the true finger centre (GT from gt.json moved
with the frame).

    python motion_test.py                       # the current main.py
    python motion_test.py ../../backup/main_v1_lines.py   # another version, for comparison

Reports, per case and overall, the error across the finger (what makes a ring sit off the finger)
and the total error, as % of the finger width, while still, while moving and while settling."""
import importlib.util
import json
import math
import os
import sys

import cv2 as cv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)                       # testdata/
ROOT = os.path.dirname(D)                       # ring_detection/
sys.path.insert(0, ROOT)
FPS = 30.0
CASES = ["c1", "c2", "c5", "c6"]


def load_module(path):
    spec = importlib.util.spec_from_file_location("tracker_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trajectory(n_still=20, n_move=60, n_settle=25, amp=110.0, rot_deg=12.0):
    """[(dx, dy, angle_deg, phase)] per frame."""
    out = [(0.0, 0.0, 0.0, "still")] * n_still
    for i in range(n_move):
        s = i / FPS
        f = 0.65
        out.append((amp * math.sin(2 * math.pi * f * s), 0.45 * amp * math.sin(2 * math.pi * 2 * f * s),
                    rot_deg * math.sin(2 * math.pi * f * s), "moving"))
    last = out[-1]
    out += [(last[0], last[1], last[2], "settle")] * n_settle
    return out


def motion_blur(img, vx, vy):
    length = math.hypot(vx, vy)
    if length < 1.0:
        return img
    size = int(math.ceil(length)) | 1
    k = np.zeros((size + 2, size + 2), np.float32)
    c = (size + 1) / 2
    cv.line(k, (int(round((c - vx / 2) * 8)), int(round((c - vy / 2) * 8))),
            (int(round((c + vx / 2) * 8)), int(round((c + vy / 2) * 8))), 1.0, 1, cv.LINE_AA, 3)
    return cv.filter2D(img, -1, k / k.sum())


def run(mod, cid, gt, lm, rng):
    case = lm[cid]
    img = cv.imread(os.path.join(D, "frames", case["image"]))
    h, w = img.shape[:2]
    pts0 = np.array(case["pts"], float)
    base, nxt = 13, 14
    bone = pts0[nxt, :2] - pts0[base, :2]
    a0 = bone / np.linalg.norm(bone)
    n0 = np.array([a0[1], -a0[0]])
    c_gt = pts0[base, :2] + 0.69 * bone + gt[cid]["centre"] * n0
    width = gt[cid]["width"]
    pivot = pts0[:, :2].mean(0)
    tr = mod.RingTracker(num_hands=1, mirrored=True)
    if hasattr(tr, "set_model"):
        tr.set_model(None)
    traj = trajectory()
    rows = []
    prev = None
    for i, (dx, dy, ang, phase) in enumerate(traj):
        M = cv.getRotationMatrix2D(tuple(pivot), ang, 1.0)
        M[:, 2] += (dx, dy)
        fr = cv.warpAffine(img, M, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
        gt_c = M[:, :2] @ c_gt + M[:, 2]
        if prev is not None:   # blur along the motion of the ring point during a 1/60 s exposure
            v = (gt_c - prev) * FPS / 60.0
            fr = motion_blur(fr, v[0], v[1])
        prev = gt_c
        fr = np.clip(fr.astype(np.float32) + rng.normal(0, 2.0, fr.shape), 0, 255).astype(np.uint8)
        info = tr.process(fr, t=i / FPS)
        if not info or info[0].get("ring_centre_px") is None:
            rows.append((phase, None, None, None))
            continue
        est = np.array(info[0]["ring_centre_px"])
        n_t = M[:, :2] @ n0
        err = est - gt_c
        rows.append((phase, abs(float(err @ n_t)) / width * 100, float(np.linalg.norm(err)) / width * 100, est / width * 100))
    tr.close()
    return rows


def summarise(rows):
    out = {}
    for phase in ("still", "moving", "settle"):
        sel = [r for r in rows if r[0] == phase]
        perp = np.array([r[1] for r in sel if r[1] is not None])
        tot = np.array([r[2] for r in sel if r[2] is not None])
        if phase == "still":   # skip the first frames (the tracker settles)
            perp, tot = perp[8:], tot[8:]
        out[phase] = dict(found=f"{len(perp)}/{len(sel) - (8 if phase == 'still' else 0)}",
                          perp_med=float(np.median(perp)) if len(perp) else None,
                          perp_p90=float(np.percentile(perp, 90)) if len(perp) else None,
                          tot_med=float(np.median(tot)) if len(tot) else None,
                          tot_p90=float(np.percentile(tot, 90)) if len(tot) else None)
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "main.py")
    mod = load_module(os.path.abspath(path))
    gt = json.load(open(os.path.join(D, "gt.json")))
    lm = json.load(open(os.path.join(D, "landmarks.json")))
    print(f"tracker: {os.path.relpath(path, ROOT)}")
    every = {"still": [], "moving": [], "settle": []}
    jitter = []
    for cid in CASES:
        rows = run(mod, cid, gt, lm, np.random.default_rng(1))
        s = summarise(rows)
        est = [r[3] for r in rows if r[0] == "settle" and r[3] is not None][8:]
        jitter += [float(np.linalg.norm(b - a)) for a, b in zip(est[:-1], est[1:])]
        for ph in every:
            every[ph] += [r for r in rows if r[0] == ph][(8 if ph == "still" else 0):]
        print(f"  {cid}: " + "  ".join(
            f"{ph} {v['found']} across {v['perp_med']:.1f}/{v['perp_p90']:.1f}% total {v['tot_med']:.1f}/{v['tot_p90']:.1f}%"
            if v["perp_med"] is not None else f"{ph} {v['found']} -" for ph, v in s.items()))
    print("  ALL (median/p90 % of finger width):")
    for ph, rows in every.items():
        perp = np.array([r[1] for r in rows if r[1] is not None])
        tot = np.array([r[2] for r in rows if r[2] is not None])
        print(f"    {ph:7s} found {len(perp)}/{len(rows)}  across {np.median(perp):5.1f} / {np.percentile(perp, 90):5.1f}"
              f"   total {np.median(tot):5.1f} / {np.percentile(tot, 90):5.1f}")
    # jitter: frame-to-frame movement of the ring while the frame doesn't move (settle phase)
    print(f"  jitter while still (median frame-to-frame move, % of width): {np.median(jitter):.2f}  p90 {np.percentile(jitter, 90):.2f}")


if __name__ == "__main__":
    main()
