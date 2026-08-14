#!/usr/bin/env python3
import json
import bpy

roles = {"target_action4", "mount_support", "mount_contact", "wrist_band", "wrist_trim"}
records = []
for obj in bpy.context.scene.objects:
    role = str(obj.get("semantic_role", ""))
    if role in roles:
        records.append({
            "name": obj.name,
            "type": obj.type,
            "role": role,
            "parent": obj.parent.name if obj.parent else None,
            "dimensions": [round(float(value), 5) for value in obj.dimensions],
            "materials": [slot.material.name if slot.material else None for slot in obj.material_slots],
        })
print("TARGET_INSPECTION=" + json.dumps(records, ensure_ascii=False, indent=2))
