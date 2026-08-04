#!/usr/bin/env python3
"""Filter existing seq-prior jsonl to higher-trust rows (no new labels).

Keep:
  - amodal_mapped (any gap; still scarce)
  - real_crop_seq with frame_gap <= max_real_gap
Drop:
  - synth_motion
  - large-gap real_crop

Optionally down-weight kept real_crop vs amodal.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-in",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/train_with_seq_prior.jsonl"),
    )
    ap.add_argument(
        "--val-in",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest/val_with_seq_prior.jsonl"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/03_network/bb8_s9_amodal_sequence_v1/s9_3_manifest"),
    )
    ap.add_argument("--max-real-gap", type=int, default=10)
    args = ap.parse_args()

    def filt(rows, allow_none_prior: bool):
        out = []
        dropped = Counter()
        kept = Counter()
        for r in rows:
            src = r.get("prior_source")
            gap = r.get("frame_gap")
            e = dict(r)
            if src == "synth_motion":
                dropped["synth_motion"] += 1
                # zero prior instead of fake motion
                for k in ("prev_corners_2d", "prev_visibility", "prev_frame_idx", "prior_source", "frame_gap", "prev_pool"):
                    e.pop(k, None)
                e["prior_source"] = None
                e["weight"] = float(e.get("weight") or 1.0) * 0.5
                out.append(e)
                kept["zeroed_synth"] += 1
                continue
            if src == "real_crop_seq":
                if gap is None or int(gap) > args.max_real_gap:
                    dropped["real_gap_too_large"] += 1
                    for k in ("prev_corners_2d", "prev_visibility", "prev_frame_idx", "prior_source", "frame_gap", "prev_pool"):
                        e.pop(k, None)
                    e["prior_source"] = None
                    e["weight"] = min(float(e.get("weight") or 1.0), 1.0)
                    out.append(e)
                    kept["zeroed_real_large_gap"] += 1
                    continue
                e["weight"] = float(e.get("weight") or 1.0) * 1.5
                kept["real_crop_kept"] += 1
                out.append(e)
                continue
            if src == "amodal_mapped":
                e["weight"] = float(e.get("weight") or 1.0) * 4.0
                kept["amodal_mapped"] += 1
                out.append(e)
                continue
            # no prior
            if allow_none_prior or src is None:
                kept["no_prior"] += 1
                out.append(e)
            else:
                dropped["other"] += 1
        return out, dict(kept), dict(dropped)

    tr, ktr, dtr = filt(load_jsonl(args.train_in), True)
    va, kva, dva = filt(load_jsonl(args.val_in), True)
    tr_out = args.out_dir / "train_trusted_prior.jsonl"
    va_out = args.out_dir / "val_trusted_prior.jsonl"
    tr_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tr) + "\n")
    va_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in va) + "\n")
    summary = {
        "max_real_gap": args.max_real_gap,
        "train": {"n": len(tr), "kept": ktr, "dropped_or_zeroed": dtr},
        "val": {"n": len(va), "kept": kva, "dropped_or_zeroed": dva},
        "outputs": [str(tr_out), str(va_out)],
        "note": "No new labels; synth and large-gap real priors zeroed. amodal_mapped upweighted.",
    }
    (args.out_dir / "TRUSTED_PRIOR_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
