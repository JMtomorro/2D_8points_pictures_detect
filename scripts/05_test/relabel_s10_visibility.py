#!/usr/bin/env python3
"""S10: re-label visibility / supervision only (corners preloaded from seed).

Keys:
  0-7 = select corner
  v   = toggle visibility of selected
  i   = toggle supervision_mask of selected
  a   = mark all visible+supervised (reset)
  z   = mark all hidden (vis=0) keep superv
  n   = save & next
  b   = back
  q   = quit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = [
    (0, 255, 255),
    (0, 200, 255),
    (0, 140, 255),
    (0, 80, 255),
    (80, 255, 80),
    (40, 220, 40),
    (255, 180, 0),
    (255, 80, 80),
]
EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--seed", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cheat-sheet",
        type=Path,
        default=Path("data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg"),
    )
    p.add_argument("--scale", type=float, default=2.5)
    p.add_argument("--cheat-width", type=int, default=440)
    p.add_argument(
        "--force-all",
        action="store_true",
        help="do not skip names already present in --output",
    )
    return p.parse_args()


def main():
    args = parse_args()
    names = [ln.strip() for ln in args.list.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    seed = json.loads(args.seed.read_text())
    labels = json.loads(args.output.read_text()) if args.output.exists() else {}

    cheat = None
    if args.cheat_sheet.exists():
        cheat = cv2.imread(str(args.cheat_sheet))
        if cheat is not None:
            h, w = cheat.shape[:2]
            nh = int(round(h * (args.cheat_width / float(w))))
            cheat = cv2.resize(cheat, (args.cheat_width, nh))
    ref_y0 = 0

    # resume: skip names already fixed in output (unless --force-all)
    start = 0
    if not args.force_all:
        while start < len(names) and names[start] in labels:
            start += 1
        if start:
            print(f"resume {start}/{len(names)}")

    idx = start
    sel = 0
    win = "s10-vis-relabel"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while idx < len(names):
        name = names[idx]
        path = args.crops / name
        base = seed.get(name)
        if base is None or not path.exists():
            print("skip missing", name)
            idx += 1
            continue
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        points = [[float(p[0]), float(p[1])] for p in base["corners_2d_amodal"]]
        if name in labels:
            visib = list(labels[name].get("visibility") or [1] * 8)
            superv = list(labels[name].get("supervision_mask") or [1] * 8)
        else:
            visib = list(base.get("visibility") or [1] * 8)
            superv = list(base.get("supervision_mask") or [1] * 8)
        # start assuming all-ones is wrong for PARTIAL — leave as seed but UI warns
        crop_w, crop_h = int(w * args.scale), int(h * args.scale)

        while True:
            vis = cv2.resize(image, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
            for a, b in EDGES:
                pa = (int(points[a][0] * args.scale), int(points[a][1] * args.scale))
                pb = (int(points[b][0] * args.scale), int(points[b][1] * args.scale))
                cv2.line(vis, pa, pb, (40, 40, 200), 1, cv2.LINE_AA)
            for i, p in enumerate(points):
                pt = (int(p[0] * args.scale), int(p[1] * args.scale))
                rad = 10 if i == sel else 7
                col = COLORS[i]
                if not visib[i]:
                    col = (80, 80, 80)
                cv2.circle(vis, pt, rad, col, -1, cv2.LINE_AA)
                if i == sel:
                    cv2.circle(vis, pt, rad + 3, (255, 255, 255), 2, cv2.LINE_AA)
                tag = str(i)
                if not visib[i]:
                    tag += "h"
                if not superv[i]:
                    tag += "i"
                cv2.putText(vis, tag, (pt[0] + 8, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            n_vis = sum(visib)
            n_sup = sum(superv)
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 64), (0, 0, 0), -1)
            cv2.putText(
                vis,
                f"[{idx+1}/{len(names)}] {name}  sel={sel}  vis={n_vis}/8 sup={n_sup}/8",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                vis,
                "0-7 select | v vis | i ignore | a all-on | z all-hide | n next | b back | q quit",
                (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 220, 255),
                1,
            )
            panel = np.full((crop_h, args.cheat_width, 3), 24, dtype=np.uint8)
            if cheat is not None:
                max_y0 = max(0, cheat.shape[0] - crop_h)
                ref_y0 = int(np.clip(ref_y0, 0, max_y0))
                chunk = cheat[ref_y0 : ref_y0 + crop_h]
                panel[: chunk.shape[0]] = chunk
            cv2.imshow(win, np.concatenate([vis, panel], axis=1))
            key = cv2.waitKey(20) & 0xFF
            if ord("0") <= key <= ord("7"):
                sel = key - ord("0")
            elif key == ord("v"):
                visib[sel] = 1 - int(visib[sel])
            elif key == ord("i"):
                superv[sel] = 1 - int(superv[sel])
            elif key == ord("a"):
                visib = [1] * 8
                superv = [1] * 8
            elif key == ord("z"):
                visib = [0] * 8
            elif key in (ord("["), ord("]")) and cheat is not None:
                ref_y0 += -40 if key == ord("[") else 40
            elif key == ord("n"):
                labels[name] = {
                    **{k: base[k] for k in (
                        "corners_2d_amodal",
                        "object_state",
                        "sequence_id",
                        "track_id",
                        "frame_idx",
                        "schema_id",
                        "bbox_definition",
                        "xyxy_frame",
                        "abs_path_orig",
                    ) if k in base},
                    "visibility": [int(x) for x in visib],
                    "supervision_mask": [int(x) for x in superv],
                    "relabel": "s10_visibility_only",
                }
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
                idx += 1
                break
            elif key == ord("b"):
                idx = max(0, idx - 1)
                break
            elif key == ord("q"):
                cv2.destroyAllWindows()
                print(f"saved {len(labels)} → {args.output}")
                return

    cv2.destroyAllWindows()
    print(f"done {len(labels)} → {args.output}")


if __name__ == "__main__":
    main()
