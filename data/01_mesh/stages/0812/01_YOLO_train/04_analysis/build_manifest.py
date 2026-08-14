#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json
from pathlib import Path

root=Path(__file__).resolve().parents[1]; records=[]
for p in sorted(root.rglob('*')):
    if p.is_file() and p.name!='delivery_manifest.json' and '__pycache__' not in p.parts:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        records.append({'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':h.hexdigest()})
payload={'package':'0812 Action4 YOLO synthetic-to-real smoke','status':'completed_with_real_domain_failure_identified','files_excluding_manifest':len(records),'files':records}
(root/'result/delivery_manifest.json').write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'files':len(records)}))
