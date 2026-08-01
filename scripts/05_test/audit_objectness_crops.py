#!/usr/bin/env python3
"""Objectness 三分类纠标（不是标角点！）

只回答一件事：这个 crop 里有没有 Action4 机身？

  1 / a = ABSENT          没有机身（桌布/手/腕带/衣服）
  2 / p = PRESENT_PARTIAL 有一点机身，但被遮挡/出画/只露局部
  3 / c = PRESENT_CLEAR   机身完整清晰可见
  Enter = 同意建议 sug
  + / - = 放大缩小
  s = 跳过   u = 撤销   q = 退出

不要点角点；本工具不标 0-7。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = ImageDraw = ImageFont = None  # type: ignore


LABELS = ["ABSENT", "PRESENT_PARTIAL", "PRESENT_CLEAR"]
KEYMAP = {
    ord("1"): "ABSENT",
    ord("a"): "ABSENT",
    ord("2"): "PRESENT_PARTIAL",
    ord("p"): "PRESENT_PARTIAL",
    ord("3"): "PRESENT_CLEAR",
    ord("c"): "PRESENT_CLEAR",
}

HELP_CN = [
    "任务：三分类 —— 有没有 Action4 机身？",
    "（不是标 8 个角点，不要点击画面）",
    "",
    "1 / a = ABSENT  没有机身",
    "      桌布、空手、只有腕带/绑带、衣服",
    "2 / p = PARTIAL 有一点机身",
    "      手挡住、只露一角、大半出画",
    "3 / c = CLEAR   机身完整清晰",
    "",
    "Enter = 同意下方 sug 建议",
    "+ / - = 放大 / 缩小画面",
    "s 跳过 | u 撤销 | q 退出",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--pending-only", action="store_true")
    p.add_argument("--scale", type=float, default=2.5)
    p.add_argument("--help-width", type=int, default=420)
    return p.parse_args()


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def save_manifest(path: Path, rows: list[dict]):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def _font(size: int = 22):
    if ImageFont is None:
        return None
    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_help_panel(height: int, width: int, sug: str, progress: str, meta: str) -> np.ndarray:
    panel = np.full((height, width, 3), 28, dtype=np.uint8)
    lines = [
        progress,
        f"建议 sug = {sug}",
        "",
        *HELP_CN,
        "",
        meta,
    ]
    if Image is not None:
        pil = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        font = _font(20)
        font_sm = _font(16)
        y = 16
        for li, line in enumerate(lines):
            f = font if li < 3 else font_sm
            color = (255, 220, 80) if li < 2 else (230, 230, 230)
            if "ABSENT" in line and line.strip().startswith("1"):
                color = (120, 120, 255)
            if "PARTIAL" in line and line.strip().startswith("2"):
                color = (80, 200, 255)
            if "CLEAR" in line and line.strip().startswith("3"):
                color = (80, 255, 120)
            draw.text((14, y), line, fill=color, font=f)
            y += 28 if li < 3 else 24
            if y > height - 30:
                break
        panel = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    else:
        y = 28
        for line in lines:
            cv2.putText(
                panel,
                line[:48],
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            y += 26
    # bottom color legend bars
    cv2.rectangle(panel, (12, height - 58), (width - 12, height - 14), (40, 40, 40), -1)
    cv2.putText(panel, "1 ABSENT", (20, height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 255), 2)
    cv2.putText(panel, "2 PARTIAL", (150, height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 200, 255), 2)
    cv2.putText(panel, "3 CLEAR", (300, height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 120), 2)
    return panel


def main():
    args = parse_args()
    rows = load_manifest(args.manifest)
    indices = [
        i
        for i, r in enumerate(rows)
        if (not args.pending_only) or r.get("needs_human_audit")
    ]
    if not indices:
        print("nothing to audit")
        return 0

    print(__doc__)
    print(f"pending={len(indices)}  窗口可拖角落缩放；按键在英文状态下使用")

    history: list[int] = []
    scale = float(args.scale)
    i = 0
    win = "objectness_audit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1100, 700)

    while i < len(indices):
        idx = indices[i]
        r = rows[idx]
        path = Path(r.get("abs_path") or "")
        im = cv2.imread(str(path)) if path.exists() else None
        if im is None:
            print("missing", path)
            i += 1
            continue

        sug = r.get("label")
        # live loop so window resize / +/- work
        while True:
            h0, w0 = im.shape[:2]
            vis = cv2.resize(
                im,
                (max(64, int(w0 * scale)), max(64, int(h0 * scale))),
                interpolation=cv2.INTER_NEAREST,
            )
            # title strip on image
            strip_h = 56
            canvas_img = cv2.copyMakeBorder(
                vis, strip_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(15, 15, 15)
            )
            cv2.putText(
                canvas_img,
                f"[{i+1}/{len(indices)}]  NOT corner labeling — class only",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas_img,
                f"sug={sug}   keys: 1=ABSENT  2=PARTIAL  3=CLEAR  Enter=OK",
                (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 255, 200),
                1,
                cv2.LINE_AA,
            )
            help_h = max(canvas_img.shape[0], 520)
            meta = (
                f"bucket={r.get('bucket')} frame={r.get('frame_idx')} "
                f"peak={r.get('peak_mean')}"
            )
            if isinstance(r.get("peak_mean"), float):
                meta = (
                    f"bucket={r.get('bucket')} frame={r.get('frame_idx')} "
                    f"peak={float(r['peak_mean']):.3f}"
                )
            help_panel = draw_help_panel(
                help_h,
                args.help_width,
                str(sug),
                f"进度 {i+1}/{len(indices)}",
                meta,
            )
            # match heights
            if canvas_img.shape[0] < help_h:
                canvas_img = cv2.copyMakeBorder(
                    canvas_img,
                    0,
                    help_h - canvas_img.shape[0],
                    0,
                    0,
                    cv2.BORDER_CONSTANT,
                    value=(15, 15, 15),
                )
            elif canvas_img.shape[0] > help_h:
                help_panel = cv2.copyMakeBorder(
                    help_panel,
                    0,
                    canvas_img.shape[0] - help_h,
                    0,
                    0,
                    cv2.BORDER_CONSTANT,
                    value=(28, 28, 28),
                )
            canvas = np.concatenate([canvas_img, help_panel], axis=1)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(50) & 0xFF
            if k == 255:
                continue
            if k in (ord("+"), ord("=")):
                scale = min(6.0, scale + 0.25)
                continue
            if k in (ord("-"), ord("_")):
                scale = max(0.75, scale - 0.25)
                continue
            if k == ord("q"):
                cv2.destroyAllWindows()
                pending = sum(1 for rr in rows if rr.get("needs_human_audit"))
                print(f"saved {args.manifest} pending={pending}")
                return 0
            if k == ord("s"):
                i += 1
                break
            if k == ord("u") and history:
                prev = history.pop()
                rows[prev]["needs_human_audit"] = True
                rows[prev]["audit_status"] = "pending"
                rows[prev]["weak"] = True
                if prev in indices:
                    i = indices.index(prev)
                save_manifest(args.manifest, rows)
                break
            lab = None
            if k in (13, 10):
                lab = sug
            elif k in KEYMAP:
                lab = KEYMAP[k]
            if lab is None:
                continue
            rows[idx]["label"] = lab
            rows[idx]["needs_human_audit"] = False
            rows[idx]["audit_status"] = "human_ok"
            rows[idx]["weak"] = False
            history.append(idx)
            save_manifest(args.manifest, rows)
            print(f"  -> {lab}  ({path.name})")
            i += 1
            break

    cv2.destroyAllWindows()
    pending = sum(1 for r in rows if r.get("needs_human_audit"))
    print(f"saved {args.manifest} pending={pending} total={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
