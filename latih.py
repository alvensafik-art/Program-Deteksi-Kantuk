"""Latih arsitektur YOLOv8s standar dari bobot acak pada pembagian asli."""
import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def konfigurasi(dataset, output):
    spec = {"path": str(dataset.resolve()), "train": "train/images", "val": "valid/images",
            "test": "test/images", "names": {0: "fokus", 1: "kantuk"}}
    for split in ("train", "valid", "test"):
        imgs = {p.stem for p in (dataset / split / "images").glob("*.jpg")}
        labels = {p.stem for p in (dataset / split / "labels").glob("*.txt")}
        if not imgs or imgs != labels:
            raise ValueError(f"Pasangan gambar dan label pada {split} tidak lengkap.")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "dataset.yaml"
    path.write_text(yaml.safe_dump(spec,sort_keys=False), encoding="utf-8")
    return path

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,default=ROOT/"eksperimen")
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--imgsz",type=int,default=160)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    spec=konfigurasi(a.dataset,a.output)
    model=YOLO("yolov8s.yaml",task="detect")
    model.train(data=str(spec), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                device=a.device, workers=0, pretrained=False, resume=False,
                optimizer="AdamW", lr0=.001, warmup_epochs=1, cos_lr=True,
                close_mosaic=3, seed=42, deterministic=True, amp=False, cache="ram",
                plots=False, project=str(a.output.resolve()), name="pelatihan")
    print("Checkpoint terpilih:", model.trainer.best)
