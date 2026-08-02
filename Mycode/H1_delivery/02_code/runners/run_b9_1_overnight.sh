#!/usr/bin/env bash
# B9.1 overnight runner — selective temporal structure fusion
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh

ROOT=data/05_test/stages/STAGE-B9_1_temporal_trial
RT=data/05_test/_runtime/B9_1
VIDEO=data/00_raw/test_video/head_left_rgb_raw.mp4
DET=data/04_train/yolo_action4_b1c_mix/weights/best.pt
CKPT=data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt
FREEZE=data/05_test/stages/STAGE-B9_softface_v1_frozen
mkdir -p "$ROOT" "$RT"

exec 9>"$RT/B9_1.lock"
flock -n 9 || { echo "another B9.1 runner holds the lock"; exit 1; }

ts() { date -Iseconds; }
mark_done() { echo "{\"stage\":\"$1\",\"finished\":\"$(ts)\",\"ok\":$2}" > "$ROOT/DONE_$1.json"; }
skip_if_done() {
  local s="$1"
  if [[ -f "$ROOT/DONE_$s.json" ]]; then
    echo "[skip] $s already done"
    return 0
  fi
  return 1
}

COMMON=(
  --video "$VIDEO"
  --detector "$DET"
  --corner-ckpt "$CKPT"
  --corner-decoder local_softargmax
  --crop-padding 1.20
  --draw-mode corners
  --vis-draw-mode all
  --ema 0
  --stride 2
)

run_bucket() {
  local outdir="$1" name="$2" start="$3" nframes="$4"; shift 4
  mkdir -p "$outdir"
  local out="$outdir/VIEW_${name}.mp4"
  local tel="$outdir/${name}.jsonl"
  echo "[$(ts)] run $outdir $name start=$start n=$nframes $*"
  python scripts/05_test/run_video_cube_overlay.py \
    "${COMMON[@]}" \
    --start-frame "$start" --max-frames "$nframes" \
    --output "$out" \
    --telemetry-jsonl "$tel" \
    --save-raw-corners \
    "$@" \
    >"$RT/${outdir##*/}_${name}.log" 2>&1
}

run_five() {
  local outdir="$1"; shift
  run_bucket "$outdir" open 0 90 "$@"
  run_bucket "$outdir" button_A 1139 120 "$@"
  run_bucket "$outdir" button_B 1498 75 "$@"
  run_bucket "$outdir" end 2550 150 "$@"
  run_bucket "$outdir" clear_control 300 120 "$@"
}

echo "===== B9.1 overnight start $(ts) =====" | tee -a "$RT/overnight.log"

# ---- S0 ----
if ! skip_if_done S0; then
  echo "[$(ts)] S0 precheck" | tee -a "$RT/overnight.log"
  test -f "$FREEZE/VIEW_B9_B8.12a_softface_all8_ema0_full.mp4"
  test -f "$ROOT/INPUT_HASHES.json"
  # smoke 20 frames soft v1
  python scripts/05_test/run_video_cube_overlay.py \
    "${COMMON[@]}" --soft-face --soft-face-version v1 --soft-face-e-temporal 0.0 \
    --start-frame 0 --max-frames 20 \
    --output "$ROOT/smoke_v1.mp4" \
    >"$RT/smoke_v1.log" 2>&1
  mark_done S0 true
fi

# ---- S1 baselines ----
if ! skip_if_done S1; then
  echo "[$(ts)] S1 baselines raw + soft v1" | tee -a "$RT/overnight.log"
  run_five "$ROOT/T0_raw"
  run_five "$ROOT/T1_v1" --soft-face --soft-face-version v1 --soft-face-e-temporal 0.0
  python scripts/05_test/make_b9_1_contact_sheet.py \
    --raw-dir "$ROOT/T0_raw" --v1-dir "$ROOT/T1_v1" --cand-dir "$ROOT/T1_v1" \
    --cand-name v1 --output "$ROOT/VIEW_B9_1_baseline_contact_sheet.jpg" \
    || true
  python3 - <<PY
import json
from pathlib import Path
root=Path("$ROOT")
base={}
for m in ["T0_raw","T1_v1"]:
  base[m]={}
  for b in ["open","button_A","button_B","end","clear_control"]:
    p=root/m/f"VIEW_{b}.json"
    if p.exists():
      d=json.loads(p.read_text())
      base[m][b]={k:d.get(k) for k in ["cross_per_inst","collapse_per_inst","corner_step_mean","step_norm_p95","high_rel_move_rate","held_rate","lost_false_draw","single_outlier_rate"]}
(root/"BASELINE_SEGMENTS.json").write_text(json.dumps(base,indent=2)+"\n")
print("BASELINE written")
PY
  mark_done S1 true
fi

# ---- S2 reliability ----
if ! skip_if_done S2; then
  echo "[$(ts)] S2 reliability calibration" | tee -a "$RT/overnight.log"
  python scripts/05_test/calibrate_corner_reliability.py \
    --output "$ROOT/reliability_calibration.json" \
    >"$RT/calib.log" 2>&1 || echo "calib failed, continue with rule scores" | tee -a "$RT/overnight.log"
  mark_done S2 true
fi

CALIB_FLAG=()
if [[ -f "$ROOT/reliability_calibration.json" ]]; then
  CALIB_FLAG=(--reliability-calib "$ROOT/reliability_calibration.json")
fi

# ---- S3 ablations ----
run_ablation() {
  local name="$1"; shift
  if skip_if_done "$name"; then return; fi
  echo "[$(ts)] $name $*" | tee -a "$RT/overnight.log"
  mkdir -p "$ROOT/$name"
  echo "{\"parent\":\"$2\",\"flags\":\"$*\",\"started\":\"$(ts)\"}" >"$ROOT/$name/run_config.json" || true
  run_five "$ROOT/$name" "$@" "${CALIB_FLAG[@]}"
  python scripts/05_test/make_b9_1_contact_sheet.py \
    --raw-dir "$ROOT/T0_raw" --v1-dir "$ROOT/T1_v1" --cand-dir "$ROOT/$name" \
    --cand-name "$name" --output "$ROOT/$name/CONTACT.jpg" || true
  mark_done "$name" true
}

# Fix run_config - simpler
if ! skip_if_done T2_raw_guard; then
  echo "[$(ts)] T2 raw guard + single-point" | tee -a "$RT/overnight.log"
  mkdir -p "$ROOT/T2_raw_guard"
  echo '{"parent":"T1_v1","mode":"t2","started":"'$(ts)'"}' >"$ROOT/T2_raw_guard/run_config.json"
  run_five "$ROOT/T2_raw_guard" --temporal-structure t2 "${CALIB_FLAG[@]}"
  python scripts/05_test/make_b9_1_contact_sheet.py \
    --raw-dir "$ROOT/T0_raw" --v1-dir "$ROOT/T1_v1" --cand-dir "$ROOT/T2_raw_guard" \
    --cand-name T2 --output "$ROOT/T2_raw_guard/CONTACT.jpg" || true
  mark_done T2_raw_guard true
fi

if ! skip_if_done T3_multiface; then
  echo "[$(ts)] T3 multiface" | tee -a "$RT/overnight.log"
  mkdir -p "$ROOT/T3_multiface"
  echo '{"parent":"T2_raw_guard","mode":"t3","started":"'$(ts)'"}' >"$ROOT/T3_multiface/run_config.json"
  run_five "$ROOT/T3_multiface" --temporal-structure t3 "${CALIB_FLAG[@]}"
  python scripts/05_test/make_b9_1_contact_sheet.py \
    --raw-dir "$ROOT/T0_raw" --v1-dir "$ROOT/T1_v1" --cand-dir "$ROOT/T3_multiface" \
    --cand-name T3 --output "$ROOT/T3_multiface/CONTACT.jpg" || true
  mark_done T3_multiface true
fi

if ! skip_if_done T4_causal; then
  echo "[$(ts)] T4 causal state machine" | tee -a "$RT/overnight.log"
  mkdir -p "$ROOT/T4_causal"
  echo '{"parent":"T3_multiface","mode":"causal_v2","started":"'$(ts)'"}' >"$ROOT/T4_causal/run_config.json"
  run_five "$ROOT/T4_causal" --temporal-structure causal_v2 "${CALIB_FLAG[@]}"
  python scripts/05_test/make_b9_1_contact_sheet.py \
    --raw-dir "$ROOT/T0_raw" --v1-dir "$ROOT/T1_v1" --cand-dir "$ROOT/T4_causal" \
    --cand-name T4 --output "$ROOT/T4_causal/CONTACT.jpg" || true
  mark_done T4_causal true
fi

if ! skip_if_done T5_offline; then
  echo "[$(ts)] T5 offline_v2 (online causal path; offline smooth labeled)" | tee -a "$RT/overnight.log"
  mkdir -p "$ROOT/T5_offline"
  echo '{"parent":"T4_causal","mode":"offline_v2","note":"online=causal; offline smoother not re-rendered if no postpass","started":"'$(ts)'"}' >"$ROOT/T5_offline/run_config.json"
  run_five "$ROOT/T5_offline" --temporal-structure offline_v2 "${CALIB_FLAG[@]}"
  python scripts/05_test/make_b9_1_contact_sheet.py \
    --raw-dir "$ROOT/T0_raw" --v1-dir "$ROOT/T1_v1" --cand-dir "$ROOT/T5_offline" \
    --cand-name T5 --output "$ROOT/T5_offline/CONTACT.jpg" || true
  mark_done T5_offline true
fi

# ---- S4 compare gates ----
echo "[$(ts)] S4 compare" | tee -a "$RT/overnight.log"
python scripts/05_test/compare_b9_1_temporal.py --root "$ROOT" --output "$ROOT/COMPARE_B9_1_ALL.json" \
  >"$RT/compare.log" 2>&1 || true

# Decide best causal for full video
BEST=$(python3 - <<'PY'
import json
from pathlib import Path
root=Path("data/05_test/stages/STAGE-B9_1_temporal_trial")
cmp=json.loads((root/"COMPARE_B9_1_ALL.json").read_text()) if (root/"COMPARE_B9_1_ALL.json").exists() else {"gates":{}}
order=["T4_causal","T3_multiface","T2_raw_guard"]
pick="T4_causal"
for c in order:
  g=cmp.get("gates",{}).get(c)
  if g and g.get("pass_local"):
    pick=c
    break
  if g:
    pick=c  # still run strongest attempted for diagnostics
print(pick)
PY
)

echo "[$(ts)] selected BEST=$BEST for optional full" | tee -a "$RT/overnight.log"

# ---- S5 static 107 if possible ----
if ! skip_if_done S5_static; then
  echo "[$(ts)] S5 static soft-face compare (v1 path; temporal is video-only)" | tee -a "$RT/overnight.log"
  if [[ -f data/03_network/bb8_b9_label_contract_v1/real_only_manifest.jsonl ]]; then
    python scripts/05_test/compare_b9_soft_face_vs_raw.py \
      --out "$ROOT/COMPARE_static_soft_v1.json" \
      >"$RT/static107.log" 2>&1 || true
  fi
  mark_done S5_static true
fi

# ---- S7 full video for best causal (always attempt; report gates honestly) ----
if ! skip_if_done S7_full; then
  echo "[$(ts)] S7 full video for $BEST" | tee -a "$RT/overnight.log"
  MODE=causal_v2
  case "$BEST" in
    T2_raw_guard) MODE=t2 ;;
    T3_multiface) MODE=t3 ;;
    T4_causal) MODE=causal_v2 ;;
    T5_offline) MODE=offline_v2 ;;
  esac
  python scripts/05_test/run_video_cube_overlay.py \
    "${COMMON[@]}" \
    --temporal-structure "$MODE" \
    "${CALIB_FLAG[@]}" \
    --start-frame 0 --max-frames 1425 \
    --output "$ROOT/FINAL_CAUSAL.mp4" \
    --telemetry-jsonl "$ROOT/FINAL_CAUSAL.jsonl" \
    --save-raw-corners \
    >"$RT/full_${BEST}.log" 2>&1 || true
  mark_done S7_full true
fi

# ---- Summary ----
python3 - <<'PY'
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone

root = Path("data/05_test/stages/STAGE-B9_1_temporal_trial")
freeze = Path("data/05_test/stages/STAGE-B9_softface_v1_frozen/VIEW_B9_B8.12a_softface_all8_ema0_full.mp4")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)

hashes = json.loads((root / "INPUT_HASHES.json").read_text()) if (root / "INPUT_HASHES.json").exists() else {}
freeze_now = sha(freeze) if freeze.exists() else None
freeze_ok = hashes.get("freeze_soft_mp4", {}).get("sha256") == freeze_now
cmp = json.loads((root / "COMPARE_B9_1_ALL.json").read_text()) if (root / "COMPARE_B9_1_ALL.json").exists() else {}
full = json.loads((root / "FINAL_CAUSAL.json").read_text()) if (root / "FINAL_CAUSAL.json").exists() else {}
v1f = json.loads(Path("data/05_test/stages/STAGE-B9_softface_v1_frozen/VIEW_B9_B8.12a_softface_all8_ema0_full.json").read_text())
dones = sorted(p.name for p in root.glob("DONE_*.json"))
calib = json.loads((root / "reliability_calibration.json").read_text()) if (root / "reliability_calibration.json").exists() else {}

lines = []
lines.append("# B9.1 Overnight Summary\n\n")
lines.append(f"- Finished (UTC): `{datetime.now(timezone.utc).isoformat()}`\n")
lines.append(f"- Freeze soft-face v1 SHA256 unchanged: **{freeze_ok}**\n")
lines.append(f"- DONE: {', '.join(dones)}\n\n")
lines.append("## Reliability calibration\n\n")
lines.append(
    f"- enabled=`{calib.get('enabled')}` auroc=`{calib.get('auroc_mean')}` "
    f"n=`{calib.get('n_samples')}` reason=`{calib.get('reason')}`\n\n"
)
lines.append("## Local gates\n\n")
for cand, g in (cmp.get("gates") or {}).items():
    lines.append(f"### {cand}\n\n")
    lines.append(f"- pass_local: **{g.get('pass_local')}**\n")
    for k, v in g.items():
        if k in {"candidate", "pass_local"}:
            continue
        lines.append(f"- `{k}`: {v}\n")
    lines.append("\n")
lines.append("## Segment metrics\n\n")
lines.append("| method | bucket | cross | collapse | step_norm_p95 | high_rel_move | held | lost_false |\n")
lines.append("|---|---|---:|---:|---:|---:|---:|---:|\n")
for m, buckets in (cmp.get("table") or {}).items():
    for b, row in (buckets or {}).items():
        if not row:
            continue
        lines.append(
            f"| {m} | {b} | {fmt(row.get('cross_per_inst'))} | {fmt(row.get('collapse_per_inst'))} | "
            f"{fmt(row.get('step_norm_p95'))} | {fmt(row.get('high_rel_move_rate'))} | "
            f"{fmt(row.get('held_rate'))} | {row.get('lost_false_draw')} |\n"
        )
lines.append("\n## Full video (FINAL_CAUSAL)\n\n")
if full:
    lines.append(f"- temporal_structure: `{full.get('temporal_structure')}`\n")
    lines.append(f"- cross={full.get('cross_per_inst')} collapse={full.get('collapse_per_inst')}\n")
    lines.append(
        f"- step_norm_p95={full.get('step_norm_p95')} held_rate={full.get('held_rate')} "
        f"lost_false_draw={full.get('lost_false_draw')}\n"
    )
    lines.append(
        f"- vs freeze v1: cross {v1f.get('cross_per_inst')}→{full.get('cross_per_inst')}, "
        f"collapse {v1f.get('collapse_per_inst')}→{full.get('collapse_per_inst')}\n"
    )
    ok_full = (
        full.get("cross_per_inst") is not None
        and full["cross_per_inst"] <= 3.02
        and full.get("collapse_per_inst") is not None
        and full["collapse_per_inst"] <= 0.238
        and (full.get("lost_false_draw") or 0) == 0
    )
    lines.append(f"- full regression gate vs v1 freeze: **{'PASS' if ok_full else 'FAIL/CHECK'}**\n")
else:
    lines.append("- FINAL_CAUSAL.json missing\n")
lines.append("\n## Promotion decision\n\n")
lines.append("- Outer delivery NOT modified by this overnight run.\n")
lines.append("- Freeze `STAGE-B9_softface_v1_frozen` must remain intact.\n")
lines.append("- Promote only if local gates + full gate + human contact-sheet review all pass.\n")
lines.append("\n## Artifacts\n\n")
lines.append(f"- Root: `{root}`\n")
lines.append("- Contact sheets: `T*/CONTACT.jpg`, `VIEW_B9_1_baseline_contact_sheet.jpg`\n")
lines.append("- Full: `FINAL_CAUSAL.mp4`\n")
lines.append("- Plan: `md记录文档/规划/0801_B9.1局部错点与遮挡时序过夜攻坚.md`\n")
lines.append("- Diary: `md记录文档/日记/0801.md` (§十三 B9.1)\n")
(root / "OVERNIGHT_SUMMARY.md").write_text("".join(lines))
print("summary written")
PY

echo "===== B9.1 overnight end $(ts) =====" | tee -a "$RT/overnight.log"
