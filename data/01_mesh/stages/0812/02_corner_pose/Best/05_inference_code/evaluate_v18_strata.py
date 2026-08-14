#!/usr/bin/env python3
"""Break V18 fixed-ID errors down by crop scale, visibility and corner ID."""

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_module(path):
    spec = importlib.util.spec_from_file_location("corner_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(values, threshold):
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(values)), "mean_px": float(values.mean()),
        "median_px": float(np.median(values)),
        "pck@0.05_diag": float((values <= threshold).mean()),
    }


def main():
    args = parse_args()
    trainer = load_module(args.trainer)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    heatmap_size = int(checkpoint["model_config"]["heatmap_size"])
    records = [row for row in trainer.load_records(args.manifest) if row["split"] == "val"]
    dataset = trainer.CornerDataset(records, heatmap_size, 1.8, False, False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = trainer.ResNetFPNCornerNet(heatmap_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    threshold = 0.05 * np.hypot(256, 256)
    groups = defaultdict(list)
    presence = defaultdict(list)
    record_index = 0
    with torch.no_grad():
        for batch in loader:
            logits, _, presence_logits = model(batch["image"].to(device))
            pred_hm, _ = trainer.decode_window(logits)
            pred = trainer.hm_to_image(
                pred_hm, batch["img_w"], batch["img_h"], heatmap_size
            )
            probs = torch.sigmoid(presence_logits).cpu().numpy()
            for local_index in range(len(pred)):
                record = records[record_index]
                record_index += 1
                if record["negative"]:
                    presence[record["negative_type"]].append(float(probs[local_index]))
                    continue
                presence["positive"].append(float(probs[local_index]))
                gt = np.asarray(record["corners_2d_crop"], dtype=np.float32)
                errors = np.linalg.norm(pred[local_index] - gt, axis=1)
                scale_key = f"{float(record['target_fraction_bucket']):.2f}"
                for corner_id, error in enumerate(errors):
                    groups[f"scale:{scale_key}"].append(float(error))
                    groups[f"corner:{corner_id}"].append(float(error))
                    visible = bool(record["visibility"][corner_id])
                    groups[f"visible:{int(visible)}"].append(float(error))
                    groups["all"].append(float(error))
    report = {
        "device": str(device), "threshold_px": threshold,
        "error_groups": {key: metrics(values, threshold) for key, values in sorted(groups.items())},
        "presence_groups": {
            key: {"n": len(values), "mean": float(np.mean(values)),
                  "median": float(np.median(values)), "max": float(np.max(values))}
            for key, values in sorted(presence.items())
        },
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "corner_id_policy": "fixed_0_to_7",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
