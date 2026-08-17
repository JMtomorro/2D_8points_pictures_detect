#!/usr/bin/env python3
"""Train a short-temporal SYNTH_ONLY corner network with exactly 8 heatmaps."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_corner_completion_v19 as v19


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--replay-manifest", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--backbone-lr", type=float, default=2e-6)
    parser.add_argument("--clip-length", type=int, default=3)
    parser.add_argument(
        "--temporal-mode", choices=("center", "causal"), default="center",
        help="center uses past+future; causal uses only current and history frames",
    )
    parser.add_argument(
        "--align-crops", action="store_true",
        help="map neighbor crops into the target crop coordinate system before fusion",
    )
    parser.add_argument("--heatmap-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=1.8)
    parser.add_argument("--temporal-sampling-weight", type=float, default=4.0)
    parser.add_argument(
        "--temporal-sampling-fraction", type=float, default=-1.0,
        help="fixed temporal draw fraction for data-scale comparisons; negative keeps legacy weighting",
    )
    parser.add_argument(
        "--samples-per-epoch", type=int, default=-1,
        help="fixed optimizer budget for fair data-scale comparisons; negative uses len(train_rows)",
    )
    parser.add_argument("--occluded-score-weight", type=float, default=0.25)
    parser.add_argument("--freeze-single-frame-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260838)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--coord-weight", type=float, default=2.0)
    parser.add_argument("--topo-weight", type=float, default=0.5)
    parser.add_argument("--vis-weight", type=float, default=0.5)
    parser.add_argument("--presence-weight", type=float, default=0.5)
    parser.add_argument("--completion-weight", type=float, default=2.0)
    parser.add_argument("--completion-topo-weight", type=float, default=0.5)
    parser.add_argument("--occluded-corner-weight", type=float, default=2.0)
    parser.add_argument("--conc-weight", type=float, default=0.35)
    parser.add_argument("--conc-target", type=float, default=0.8)
    parser.add_argument("--hm-loss", default="spatial_ce")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        crop_image = row.get("crop_image")
        if crop_image and not Path(crop_image).is_absolute():
            row["crop_image"] = str((path.parent / crop_image).resolve())
    return rows


def expand_conv_weight(weight: torch.Tensor, clip_length: int) -> torch.Tensor:
    """Place the frozen RGB stem in the center frame; neighbors start at zero."""
    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError("expected RGB conv weight")
    if clip_length < 3 or clip_length % 2 == 0:
        raise ValueError("clip_length must be odd and >=3")
    expanded = weight.new_zeros((weight.shape[0], 3 * clip_length, *weight.shape[2:]))
    center = clip_length // 2
    expanded[:, 3 * center : 3 * (center + 1)] = weight
    return expanded


def temporal_indices(timestep: int, length: int, clip_length: int,
                     mode: str = "center") -> list[int]:
    if mode == "causal":
        offsets = range(-(clip_length - 1), 1)
    elif mode == "center":
        radius = clip_length // 2
        offsets = range(-radius, radius + 1)
    else:
        raise ValueError(f"unknown temporal mode: {mode}")
    return [min(max(timestep + offset, 0), length - 1) for offset in offsets]


def neighbor_to_target_matrix(neighbor: dict, target: dict,
                              crop_size: int) -> np.ndarray:
    """Affine map from a stored neighbor crop into the target crop coordinates."""
    required = ("crop_center_full_px", "crop_side_full_px")
    if neighbor is target or any(key not in neighbor or key not in target for key in required):
        return np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    neighbor_center = np.asarray(neighbor["crop_center_full_px"], dtype=np.float64)
    target_center = np.asarray(target["crop_center_full_px"], dtype=np.float64)
    neighbor_side = float(neighbor["crop_side_full_px"])
    target_side = max(float(target["crop_side_full_px"]), 1e-6)
    scale = neighbor_side / target_side
    half = float(crop_size) * 0.5
    translation = (neighbor_center - target_center) * (crop_size / target_side)
    translation += half * (1.0 - scale)
    return np.asarray([
        [scale, 0.0, translation[0]],
        [0.0, scale, translation[1]],
    ], dtype=np.float32)


class TemporalCornerNet(v19.ResNetFPNCornerNet):
    def __init__(self, heatmap_size: int, clip_length: int,
                 temporal_mode: str = "center"):
        super().__init__(heatmap_size)
        stem_conv = self.stem[0]
        self.temporal_adapter = nn.Conv2d(
            3 * (clip_length - 1), stem_conv.out_channels,
            stem_conv.kernel_size, stem_conv.stride, stem_conv.padding,
            bias=False,
        )
        nn.init.zeros_(self.temporal_adapter.weight)
        self.clip_length = int(clip_length)
        self.temporal_mode = temporal_mode

    def forward(self, x: torch.Tensor, completion_only: bool = False):
        frames = torch.chunk(x, self.clip_length, dim=1)
        center_index = (
            self.clip_length - 1 if self.temporal_mode == "causal"
            else self.clip_length // 2
        )
        center = frames[center_index]
        differences = torch.cat([
            frame - center for index, frame in enumerate(frames)
            if index != center_index
        ], dim=1)
        x = self.stem[0](center) + self.temporal_adapter(differences)
        x = self.stem[1](x)
        x = self.stem[2](x)
        x = self.stem[3](x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="nearest")
        feat = self.smooth(p1)
        completion_xy = self.completion_head(feat).reshape(-1, 8, 2)
        if completion_only:
            return completion_xy
        logits = F.interpolate(
            self.head(feat), size=(self.heatmap_size, self.heatmap_size),
            mode="bilinear", align_corners=True,
        )
        return logits, self.vis_head(feat), self.presence_head(feat).squeeze(1), completion_xy


def initialize_from_single_frame(model: TemporalCornerNet, checkpoint: dict) -> bool:
    """Load compatible weights; preserve a temporal adapter when resuming post-training."""
    source = checkpoint["model"]
    target = model.state_dict()
    temporal_adapter_restored = False
    for key, value in source.items():
        if key in target and target[key].shape == value.shape:
            target[key] = value
            temporal_adapter_restored |= key.startswith("temporal_adapter")
    model.load_state_dict(target)
    if not temporal_adapter_restored:
        nn.init.zeros_(model.temporal_adapter.weight)
    return temporal_adapter_restored


class TemporalCornerDataset(Dataset):
    def __init__(self, rows: list[dict], clip_length: int, heatmap_size: int,
                 sigma: float, augment: bool, temporal_mode: str = "center",
                 align_crops: bool = False):
        self.rows = rows
        self.clip_length = clip_length
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment
        self.temporal_mode = temporal_mode
        self.align_crops = align_crops
        self.sequence_lookup: dict[str, list[dict]] = {}
        for row in rows:
            self.sequence_lookup.setdefault(row["sequence_id"], []).append(row)
        for sequence in self.sequence_lookup.values():
            sequence.sort(key=lambda row: int(row["timestep"]))
        grid = torch.arange(heatmap_size, dtype=torch.float32)
        self.yy, self.xx = torch.meshgrid(grid, grid, indexing="ij")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        sequence = self.sequence_lookup[row["sequence_id"]]
        timestep = int(row["timestep"])
        neighbors = temporal_indices(
            timestep, len(sequence), self.clip_length, self.temporal_mode
        )
        images = []
        brightness = random.uniform(0.88, 1.12) if self.augment else 1.0
        for neighbor in neighbors:
            neighbor_row = sequence[neighbor]
            image = cv2.imread(neighbor_row["crop_image"], cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(neighbor_row["crop_image"])
            if self.align_crops:
                matrix = neighbor_to_target_matrix(neighbor_row, row, int(row.get("crop_size", 256)))
                image = cv2.warpAffine(
                    image, matrix, (int(row.get("crop_size", 256)), int(row.get("crop_size", 256))),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
                )
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            image = np.clip(image * brightness, 0.0, 1.0)
            image = (image - IMAGENET_MEAN) / IMAGENET_STD
            images.append(torch.from_numpy(image.transpose(2, 0, 1)).float())
        image_tensor = torch.cat(images, dim=0)

        negative = bool(row.get("negative", False))
        corners = np.asarray(row["corners_2d_crop"], dtype=np.float32)
        valid = np.asarray(row["corner_valid"], dtype=bool)
        visibility = np.asarray(row["visibility"], dtype=np.float32)
        crop_size = int(row.get("crop_size", 256))
        safe = corners.copy()
        safe[:, 0] = np.clip(safe[:, 0], 0, crop_size - 1)
        safe[:, 1] = np.clip(safe[:, 1], 0, crop_size - 1)
        hm_xy = torch.from_numpy(safe) * ((self.heatmap_size - 1) / max(crop_size - 1, 1))
        dx = self.xx[None] - hm_xy[:, 0, None, None]
        dy = self.yy[None] - hm_xy[:, 1, None, None]
        heatmaps = torch.exp(-(dx.square() + dy.square()) / (2 * self.sigma**2))
        heatmaps *= torch.from_numpy(valid.astype(np.float32))[:, None, None]
        return {
            "image": image_tensor,
            "heatmaps": heatmaps,
            "corners_heatmap": hm_xy,
            "corners_image": torch.from_numpy(corners),
            "corner_valid": torch.from_numpy(valid),
            "visibility": torch.from_numpy(visibility),
            "object_present": float(not negative),
            "sample_id": row["sample_id"],
            "crop_image": row["crop_image"],
            "img_w": crop_size,
            "img_h": crop_size,
            "negative": float(negative),
            "negative_type": row.get("negative_type") or "positive",
        }


def make_replay_rows(rows: list[dict]) -> list[dict]:
    output = []
    for row in rows:
        item = dict(row)
        item["sequence_id"] = f"replay_{row['sample_id']}"
        item["timestep"] = 0
        item["clip_length"] = 1
        item["temporal_source"] = "replay_single_frame"
        output.append(item)
    return output


def passes_replay_gate(candidate: dict, baseline: dict,
                       pck_tolerance: float = 0.003,
                       neg_fp_tolerance: float = 0.005,
                       occluded_pck_tolerance: float = 0.003) -> bool:
    """Prevent a temporal checkpoint from replacing V27 by sacrificing replay."""
    result = (
        float(candidate["pck@0.05_diag"])
        >= float(baseline["pck@0.05_diag"]) - pck_tolerance
        and float(candidate["neg_fp_at_conf_min"])
        <= float(baseline["neg_fp_at_conf_min"]) + neg_fp_tolerance
    )
    if "strata" in candidate and "strata" in baseline:
        result = result and (
            float(candidate["strata"]["fused_occluded"]["pck@0.05_diag"])
            >= float(baseline["strata"]["fused_occluded"]["pck@0.05_diag"])
            - occluded_pck_tolerance
        )
    return result


def passes_temporal_gate(
    candidate: dict, baseline: dict, pck_tolerance: float = 0.003,
    occluded_pck_tolerance: float = 0.003,
) -> bool:
    result = (
        float(candidate["pck@0.05_diag"])
        >= float(baseline["pck@0.05_diag"]) - pck_tolerance
    )
    if "strata" in candidate and "strata" in baseline:
        result = result and (
            float(candidate["strata"]["fused_occluded"]["pck@0.05_diag"])
            >= float(baseline["strata"]["fused_occluded"]["pck@0.05_diag"])
            - occluded_pck_tolerance
        )
    return result


def configure_train_mode(model: TemporalCornerNet,
                         freeze_single_frame: bool) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = (
            name.startswith("temporal_adapter") or not freeze_single_frame
        )
    if freeze_single_frame:
        # Frozen weights are insufficient: BatchNorm running statistics must also
        # remain bit-exact to the V27 checkpoint during temporal-only training.
        model.eval()
        model.temporal_adapter.train()
    else:
        model.train()


def domain_sampling_weights(rows: list[dict], temporal_fraction: float,
                            legacy_temporal_weight: float) -> torch.Tensor:
    temporal = np.asarray([
        str(row.get("domain", "")).endswith("_temporal_synth") for row in rows
    ], dtype=bool)
    if 0.0 < temporal_fraction < 1.0:
        temporal_count = int(temporal.sum())
        replay_count = int((~temporal).sum())
        if temporal_count == 0 or replay_count == 0:
            raise ValueError("fixed domain sampling requires temporal and replay rows")
        values = np.where(
            temporal,
            temporal_fraction / temporal_count,
            (1.0 - temporal_fraction) / replay_count,
        )
    else:
        values = np.where(temporal, legacy_temporal_weight, 1.0)
    return torch.as_tensor(values, dtype=torch.double)


def loader(rows: list[dict], args: argparse.Namespace, train: bool) -> DataLoader:
    dataset = TemporalCornerDataset(
        rows, args.clip_length, args.heatmap_size, args.sigma, train,
        args.temporal_mode, args.align_crops,
    )
    sampler = None
    shuffle = False
    if train:
        weights = domain_sampling_weights(
            rows, args.temporal_sampling_fraction, args.temporal_sampling_weight
        )
        generator = torch.Generator().manual_seed(args.seed)
        num_samples = (
            args.samples_per_epoch if args.samples_per_epoch > 0 else len(rows)
        )
        sampler = WeightedRandomSampler(
            weights, num_samples=num_samples, replacement=True, generator=generator
        )
    return DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=args.num_workers, pin_memory=True, drop_last=train,
    )


def evaluate_split(model, rows, args, device) -> dict:
    return v19.evaluate(
        model, loader(rows, args, False), device,
        pck_thresh_px=0.05 * float(np.hypot(256, 256)),
        visibility_threshold=0.30,
        concentration_threshold=0.70,
        completion_alpha=1.0,
    )


def main() -> None:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise FileExistsError(f"{args.output} exists; use --force")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    temporal = load_jsonl(args.manifest)
    if any(row.get("compliance") != "SYNTH_ONLY" for row in temporal):
        raise ValueError("non-synthetic temporal input refused")
    replay = make_replay_rows(load_jsonl(args.replay_manifest))
    train_rows = [row for row in temporal + replay if row["split"] == "train"]
    temporal_val = [row for row in temporal if row["split"] == "val"]
    replay_val = [row for row in replay if row["split"] == "val"]
    combined_val = temporal_val + replay_val

    checkpoint = torch.load(args.init, map_location="cpu", weights_only=False)
    model = TemporalCornerNet(
        args.heatmap_size, args.clip_length, args.temporal_mode
    )
    temporal_adapter_restored = initialize_from_single_frame(model, checkpoint)
    model.to(device)
    backbone_names = ("stem", "layer1", "layer2", "layer3", "layer4")
    backbone, heads = [], []
    for name, parameter in model.named_parameters():
        (backbone if name.startswith(backbone_names) else heads).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": args.backbone_lr},
        {"params": heads, "lr": args.learning_rate},
    ], weight_decay=1e-4)
    train_loader = loader(train_rows, args, True)

    initial_temporal = evaluate_split(model, temporal_val, args, device)
    initial_replay = evaluate_split(model, replay_val, args, device)
    initial_score = (
        float(initial_temporal["pck@0.05_diag"])
        + args.occluded_score_weight
        * float(initial_temporal["strata"]["fused_occluded"]["pck@0.05_diag"])
        + 0.20 * float(initial_replay["pck@0.05_diag"])
    )

    def checkpoint_payload(epoch: int) -> dict:
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "model_config": {
                "architecture": "ResNet18_FPN_zero_init_temporal_residual",
                "clip_length": args.clip_length,
                "input_channels": 3 * args.clip_length,
                "heatmap_size": args.heatmap_size,
                "heatmap_outputs": 8,
                "corner_id_policy": "fixed_0_to_7",
                "temporal_mode": args.temporal_mode,
                "crop_alignment": "neighbor_to_target_affine" if args.align_crops else "none",
            },
            "compliance": "SYNTH_ONLY",
        }

    baseline_record = {
        "epoch": 0, "train_loss": None, "score": initial_score,
        "temporal": initial_temporal, "replay": initial_replay,
        "replay_gate_passed": True, "temporal_gate_passed": True,
    }
    best = {
        "score": initial_score,
        "payload": checkpoint_payload(0),
        "record": baseline_record,
    }
    torch.save(best["payload"], args.output / "initial_center_only.pt")
    torch.save(best["payload"], args.output / "best.pt")
    history = []
    for epoch in range(1, args.epochs + 1):
        freeze_single_frame = epoch <= args.freeze_single_frame_epochs
        configure_train_mode(model, freeze_single_frame)
        losses = []
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            logits, visibility, presence, completion = model(image)
            loss, _ = v19.masked_loss(
                logits, batch["heatmaps"].to(device),
                batch["corners_heatmap"].to(device),
                batch["corner_valid"].to(device), visibility,
                batch["visibility"].to(device), presence,
                batch["object_present"].to(device), completion, args,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        temporal_metrics = evaluate_split(model, temporal_val, args, device)
        replay_metrics = evaluate_split(model, replay_val, args, device)
        score = (
            float(temporal_metrics["pck@0.05_diag"])
            + args.occluded_score_weight
            * float(temporal_metrics["strata"]["fused_occluded"]["pck@0.05_diag"])
            + 0.20 * float(replay_metrics["pck@0.05_diag"])
        )
        replay_gate_passed = passes_replay_gate(replay_metrics, initial_replay)
        temporal_gate_passed = passes_temporal_gate(temporal_metrics, initial_temporal)
        record = {
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "score": score, "temporal": temporal_metrics, "replay": replay_metrics,
            "replay_gate_passed": replay_gate_passed,
            "temporal_gate_passed": temporal_gate_passed,
        }
        history.append(record)
        payload = checkpoint_payload(epoch)
        torch.save(payload, args.output / "last.pt")
        if replay_gate_passed and temporal_gate_passed and score > best["score"]:
            best = {"score": score, "payload": payload, "record": record}
            torch.save(payload, args.output / "best.pt")
        print(json.dumps({
            "epoch": epoch, "loss": record["train_loss"], "score": score,
            "temporal_pck": temporal_metrics["pck@0.05_diag"],
            "temporal_occ_pck": temporal_metrics["strata"]["fused_occluded"]["pck@0.05_diag"],
            "replay_pck": replay_metrics["pck@0.05_diag"],
            "replay_gate_passed": replay_gate_passed,
            "temporal_gate_passed": temporal_gate_passed,
        }))

    learned_adapter_selected = int(best["record"]["epoch"]) > 0
    summary = {
        "version": (
            "V51_aligned_causal_short_temporal_8_heatmap"
            if args.temporal_mode == "causal" and args.align_crops
            else "V38_short_temporal_8_heatmap"
        ),
        "best_epoch": best["record"]["epoch"],
        "best_score": best["score"],
        "initial_score": initial_score,
        "score_gain_over_center_only": best["score"] - initial_score,
        "learned_adapter_selected": learned_adapter_selected,
        "temporal_adapter_restored_from_init": temporal_adapter_restored,
        "initial_center_only": {
            "temporal": initial_temporal, "replay": initial_replay,
        },
        "best": {
            "temporal": best["record"]["temporal"],
            "replay": best["record"]["replay"],
        },
        "contract": {
            "input": f"{args.clip_length} consecutive RGB crops",
            "output": "8 fixed-ID heatmaps + visibility/presence/completion auxiliaries",
            "heatmap_outputs": 8,
            "center_frame_initialization": "bit-exact V27 when temporal residual is zero",
            "best_checkpoint_gate": "replay PCK drop <= 0.003 and negative FP rise <= 0.005",
            "temporal_checkpoint_gate": "temporal PCK drop <= 0.003 and score exceeds center-only epoch 0",
            "temporal_mode": args.temporal_mode,
            "crop_alignment": "neighbor_to_target_affine" if args.align_crops else "none",
            "occluded_score_weight": args.occluded_score_weight,
            "initialization": str(args.init),
            "temporal_sampling_fraction": args.temporal_sampling_fraction,
            "samples_per_epoch": (
                args.samples_per_epoch if args.samples_per_epoch > 0 else len(train_rows)
            ),
        },
        "data": {
            "temporal_manifest": str(args.manifest),
            "replay_manifest": str(args.replay_manifest),
            "train": len(train_rows), "temporal_val": len(temporal_val),
            "replay_val": len(replay_val),
        },
        "compliance": "SYNTH_ONLY",
    }
    (args.output / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
