"""Pilih ambang dari valid, lalu hitung metrik deteksi pada test."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO
from metrik import kumpulkan, ringkas

ROOT = Path(__file__).resolve().parent

def data_split(dataset, split, model, size):
    files=sorted((dataset/split/"images").glob("*.jpg"))
    labels=[]; pred=[]
    for i in range(0,len(files),16):
        batch=files[i:i+16]
        results=model.predict([str(p) for p in batch],device="cpu",imgsz=size,conf=.001,
                              iou=.7,max_det=300,verbose=False)
        for p,r in zip(batch,results,strict=True):
            labels.append(np.fromstring((dataset/split/"labels"/(p.stem+".txt")).read_text(),sep=" ").reshape(-1,5))
            boxes=r.boxes.cpu()
            pred.append(np.column_stack([boxes.xyxyn.numpy(),boxes.conf.numpy(),boxes.cls.numpy()]))
    return files, labels, pred

def evaluasi(dataset, run, out):
    args=yaml.safe_load((run/"args.yaml").read_text())
    weight=run/"weights"/"best.pt"
    model=YOLO(weight)
    assert model.names=={0:"fokus",1:"kantuk"}
    size=args["imgsz"]
    out.mkdir(parents=True,exist_ok=True)
    _,gt,pred=data_split(dataset,"valid",model,size)
    matches=kumpulkan(gt,pred)
    thresholds=np.arange(.01,.96,.01)
    f1=[np.mean([row["F1"] for row in ringkas(matches,float(q))]) for q in thresholds]
    threshold=round(float(thresholds[np.argmax(f1)]),2)
    pd.DataFrame({"confidence":thresholds,"F1_makro_valid":f1}).to_csv(out/"ambang_valid.csv",index=False)
    files,gt,pred=data_split(dataset,"test",model,size)
    rows=ringkas(kumpulkan(gt,pred),threshold)
    pd.DataFrame(rows).to_csv(out/"uji.csv",index=False)
    detail=[]
    for file,p in zip(files,pred):
        for x1,y1,x2,y2,skor,cls in p[p[:,4]>=threshold]:
            detail.append([file.name,model.names[int(cls)],skor,x1,y1,x2,y2])
    pd.DataFrame(detail,columns=["Citra","Kelas","Skor","x1","y1","x2","y2"]).to_csv(out/"prediksi_uji.csv",index=False)
    log=pd.read_csv(run/"results.csv",skipinitialspace=True)
    stat=log.loc[log["metrics/mAP50-95(B)"].idxmax()]
    shutil.copy2(weight,out/"yolov8s_kantuk.pt")
    shutil.copy2(run/"results.csv",out/"riwayat.csv")
    shutil.copy2(run/"args.yaml",out/"konfigurasi_latih.yaml")
    info=dict(arsitektur=args["model"],pretrained=args["pretrained"],imgsz=size,
              epoch=int(stat.epoch),epochs=len(log),confidence=threshold,
              sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
    (out/"model.json").write_text(json.dumps(info,indent=2))
    print(info,rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,default=ROOT)
    p.add_argument("--run",type=Path,default=ROOT/"eksperimen/pelatihan")
    p.add_argument("--hasil",type=Path,default=ROOT/"hasil")
    a=p.parse_args()
    evaluasi(a.dataset,a.run,a.hasil)
