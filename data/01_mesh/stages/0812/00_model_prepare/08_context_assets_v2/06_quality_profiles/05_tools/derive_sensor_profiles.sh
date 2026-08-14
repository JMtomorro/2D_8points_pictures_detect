#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
hq_dir="$root_dir/00_hq_master"
video_dir="$root_dir/01_video_match"
extreme_dir="$root_dir/02_extreme_random"

mkdir -p "$video_dir" "$extreme_dir"

for source in "$hq_dir"/*.png; do
    stem="$(basename "$source" .png)"
    ffmpeg -hide_banner -loglevel error -y -i "$source" \
        -vf "scale=1280:976:flags=lanczos,eq=contrast=0.94:brightness=-0.010:saturation=0.88,gblur=sigma=0.24,noise=alls=2.6:allf=t+u,vignette=PI/5" \
        -q:v 3 -pix_fmt yuvj420p "$video_dir/${stem/hq_/video_}.jpg"

    ffmpeg -hide_banner -loglevel error -y -i "$source" \
        -vf "scale=1280:976:flags=lanczos,eq=contrast=0.88:brightness=-0.105:saturation=0.72,colorbalance=bs=.045:gs=.018,gblur=sigma=0.45:sigmaV=1.65:steps=2,noise=alls=8.5:allf=t+u,vignette=PI/3.6" \
        -q:v 5 -pix_fmt yuvj420p "$extreme_dir/${stem/hq_/extreme_dark_motion_}.jpg"

    ffmpeg -hide_banner -loglevel error -y -i "$source" \
        -vf "scale=1280:976:flags=lanczos,eq=contrast=1.04:brightness=0.035:saturation=0.80,colorbalance=rs=.080:gs=.020:bh=.018,gblur=sigma=0.32,noise=alls=4.2:allf=t+u,vignette=PI/6.5" \
        -q:v 4 -pix_fmt yuvj420p "$extreme_dir/${stem/hq_/extreme_warm_highlight_}.jpg"
done
