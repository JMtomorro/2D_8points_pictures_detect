#!/usr/bin/env python3
"""Check source and derivative YOLO label counts against a render manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def lines(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--source-root',required=True); parser.add_argument('--derivative-labels'); parser.add_argument('--output',required=True); args=parser.parse_args()
    source=Path(args.source_root); records=json.loads((source/'source_renders/manifest.json').read_text())['records']; expected={record['scene']:record['target_count'] for record in records}
    source_errors=[]
    for scene,count in expected.items():
        actual=lines(source/'source_renders/labels'/f'{scene}.txt')
        if actual != count: source_errors.append({'scene':scene,'expected':count,'actual':actual})
    derivative_errors=[]; derivative_checked=0
    if args.derivative_labels:
        for path in Path(args.derivative_labels).glob('*/*.txt'):
            scene='_'.join(path.stem.split('_')[:2]); actual=lines(path); derivative_checked+=1
            if scene not in expected or actual != expected[scene]: derivative_errors.append({'file':path.name,'expected':expected.get(scene),'actual':actual})
    report={'source_scenes_checked':len(records),'source_mismatches':source_errors,'derivative_labels_checked':derivative_checked,'derivative_mismatches':derivative_errors,'passed':not source_errors and not derivative_errors}
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))


if __name__=='__main__': main()

