#!/usr/bin/env python3
from pathlib import Path
import cv2
import numpy as np

root=Path('/tmp/action4_0813/09_dataset_v6_strong_sensor/dataset/images/train')
rows=[]
for stem in ('v5_0005','v5_0007','v5_0008','v5_0015'):
    tiles=[]
    for suffix in ('clean','strong','severe','severe_b'):
        image=cv2.imread(str(root/f'{stem}_{suffix}.jpg'))
        image=cv2.resize(image,(512,390)); cv2.putText(image,f'{stem} {suffix}',(8,28),0,.7,(0,255,0),2,cv2.LINE_AA); tiles.append(image)
    rows.append(np.hstack(tiles))
cv2.imwrite('/tmp/action4_0813/result/04_comparison/v6_variant_sheet.jpg',np.vstack(rows))
