#!/usr/bin/env python3
import argparse,json
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('--baseline',required=True); p.add_argument('--improved',required=True); p.add_argument('--output',required=True); a=p.parse_args()
b=json.loads(Path(a.baseline).read_text()); i=json.loads(Path(a.improved).read_text())
keys=['frames_ge_1_fraction','frames_eq_2_fraction','mean_detections_per_frame','mean_detection_confidence','mean_consecutive_iou_proxy']
report={'baseline':b,'improved':i,'delta':{k:i[k]-b[k] for k in keys},'interpretation_limits':'No manual ground truth: count/continuity are diagnostic proxies, not precision or recall.'}
Path(a.output).write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))

