#!/usr/bin/env python3
"""Select the least intrusive GPU: most free memory, then lowest utilization."""
from __future__ import annotations

import csv
import io
import json
import subprocess


query = [
    "nvidia-smi",
    "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
    "--format=csv,noheader,nounits",
]
rows = []
for values in csv.reader(io.StringIO(subprocess.check_output(query, text=True))):
    index, uuid, name, total, used, free, utilization, temperature = [x.strip() for x in values]
    rows.append({
        "index": int(index), "uuid": uuid, "name": name,
        "memory_total_mib": int(total), "memory_used_mib": int(used), "memory_free_mib": int(free),
        "utilization_percent": int(utilization), "temperature_c": int(temperature),
    })
selected = max(rows, key=lambda row: (row["memory_free_mib"], -row["utilization_percent"]))
print(json.dumps({"selected_physical_gpu": selected["index"], "selected": selected, "snapshot": rows}, ensure_ascii=False))
