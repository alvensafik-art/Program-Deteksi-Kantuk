from pathlib import Path
import tempfile
import json
import time

import cv2
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
HASIL = ROOT / "hasil"
info = json.loads((HASIL / "model.json").read_text())
st.set_page_config(page_title="Deteksi Kantuk", layout="wide")
st.title("Deteksi kantuk")
st.caption("Praktikum Visi Komputer  /  YOLOv8s  /  Fokus dan kantuk")

@st.cache_resource
def model(checksum):
    return YOLO(HASIL / "yolov8s_kantuk.pt")

def deteksi(frame, ambang, abu):
    if abu:
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return model(info["sha256"]).predict(frame, conf=ambang, imgsz=info["imgsz"], iou=.7, verbose=False)[0]

def tabel(result):
    return pd.DataFrame([
        [result.names[int(b.cls.item())], b.conf.item(), *b.xyxy[0].tolist()]
        for b in result.boxes
    ], columns=["Kelas", "Confidence", "x1", "y1", "x2", "y2"])

mode = st.radio("Halaman", ["Analisis dataset", "Deteksi gambar", "Deteksi video"], horizontal=True)
if mode == "Analisis dataset":
    inv = pd.read_csv(HASIL / "inventaris.csv")
    for col, nama, n in zip(st.columns(3), ["Latih", "Validasi", "Uji"], inv.Citra):
        col.metric(nama, f"{n:,}".replace(",", ".") + " citra")
    st.caption("kntk2 v2 · Citra abu-abu berukuran 640 × 640. Augmentasi menghasilkan beberapa versi citra sumber.")
    with st.expander("Distribusi anotasi per kelas"):
        st.dataframe(inv[["Split","Citra","Fokus","Kantuk"]],hide_index=True)
    df = pd.read_csv(HASIL / "riwayat.csv", skipinitialspace=True)
    df["Epoch"] = df["epoch"]
    cols = {"metrics/precision(B)":"Precision", "metrics/recall(B)":"Recall",
            "metrics/mAP50(B)":"mAP50","metrics/mAP50-95(B)":"mAP50–95"}
    st.subheader("Perkembangan pada data validasi")
    st.line_chart(df.rename(columns=cols).set_index("Epoch")[list(cols.values())])
    st.caption("mAP50 menilai kecocokan kotak pada IoU 0,50. mAP50–95 merata-ratakan AP pada sepuluh ambang IoU dari 0,50 hingga 0,95.")
    st.write(f"YOLOv8s dilatih dari bobot acak. Checkpoint terpilih pada epoch {info['epoch']} dari {info['epochs']}, ukuran masukan {info['imgsz']} piksel.")
    with st.expander("Loss pelatihan"):
        st.line_chart(df.set_index("Epoch")[["train/box_loss","train/cls_loss","train/dfl_loss"]])
    st.subheader("Evaluasi pada data uji")
    hasil = HASIL / "uji.csv"
    if hasil.exists():
        st.dataframe(pd.read_csv(hasil).round(4), hide_index=True)
        st.caption(f"TP, FP, FN, precision dan recall memakai ambang skor {info['confidence']:.2f} dari validasi dan IoU pencocokan 0,50.")
        st.download_button("Unduh hasil uji", hasil.read_bytes(), "evaluasi_test.csv")
    else:
        st.info("Jalankan python evaluasi.py untuk menampilkan metrik uji.")
else:
    ambang = st.sidebar.slider("Ambang confidence", 0.01, 0.99, float(info["confidence"]), 0.01)
    abu = st.sidebar.checkbox("Konversi masukan ke abu-abu", True)
    st.caption("Kotak menunjukkan kondisi visual tiap objek pada frame. Prediksi sesaat belum mengukur durasi kantuk.")
    if mode == "Deteksi gambar":
        import numpy as np
        sumber = st.radio("Sumber gambar", ["Contoh data uji", "Unggah gambar", "Foto kamera"], horizontal=True)
        if sumber == "Contoh data uji":
            gambar = sorted((ROOT / "test/images").glob("*"))
            file = st.selectbox("Gambar uji", gambar, format_func=lambda p:p.name)
        elif sumber == "Foto kamera":
            file = st.camera_input("Ambil foto")
        else:
            file = st.file_uploader("Pilih gambar", type=["jpg","jpeg","png","webp"])
        if file:
            try:
                rgb = np.asarray(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
                result = deteksi(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), ambang, abu)
                left, right = st.columns(2)
                left.image(result.plot(), channels="BGR", caption="Prediksi YOLOv8s")
                if sumber == "Contoh data uji":
                    label = (ROOT / "test/labels" / (file.stem + ".txt")).read_text()
                    anotasi = [model(info["sha256"]).names[int(row.split()[0])] for row in label.splitlines() if row.strip()]
                    manual = rgb.copy()
                    h, w = rgb.shape[:2]
                    for line in label.splitlines():
                        if not line.strip():
                            continue
                        cls, x, y, bw, bh = map(float,line.split())
                        p1=(int((x-bw/2)*w), int((y-bh/2)*h))
                        p2=(int((x+bw/2)*w), int((y+bh/2)*h))
                        cv2.rectangle(manual,p1,p2,(255,160,10),2)
                        cv2.putText(manual,model(info["sha256"]).names[int(cls)],(max(0,p1[0]),max(15,p1[1])),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,160,10),2)
                    right.image(manual,caption="Anotasi manual · "+", ".join(anotasi))
                data = tabel(result)
                if data.empty:
                    st.info("Tidak ada objek yang melewati ambang confidence.")
                else:
                    st.dataframe(data, hide_index=True)
            except (OSError, ValueError) as exc:
                st.error(f"Gambar gagal dibaca: {exc}")
    else:
        file = st.file_uploader("Pilih video", type=["mp4","avi","mov","mkv"])
        if file and st.button("Analisis video"):
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / ("video" + Path(file.name).suffix)
                path.write_bytes(file.getbuffer())
                cap = cv2.VideoCapture(str(path))
                fps = cap.get(cv2.CAP_PROP_FPS)
                preview = st.empty()
                rows = []
                awal = time.perf_counter()
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        result = deteksi(frame, ambang, abu)
                        labels = [result.names[int(i)] for i in result.boxes.cls.tolist()]
                        idx = len(rows)
                        rows.append([idx, idx/fps if fps > 0 else None, labels.count("fokus"), labels.count("kantuk")])
                        if idx % 5 == 0:
                            preview.image(result.plot(), channels="BGR", width=640)
                finally:
                    cap.release()
                if rows:
                    preview.image(result.plot(), channels="BGR", width=640)
                    data = pd.DataFrame(rows, columns=["Frame","Detik","Fokus","Kantuk"])
                    st.metric("Frame dengan minimal satu objek kantuk", f"{(data.Kantuk > 0).sum()} / {len(data)}")
                    st.caption(f"Kecepatan pemrosesan termasuk tampilan: {len(rows)/(time.perf_counter()-awal):.1f} frame/detik.")
                    st.line_chart(data.set_index("Frame")[["Fokus","Kantuk"]])
                    st.download_button("Unduh hasil per frame", data.to_csv(index=False), "deteksi_video.csv")
                else:
                    st.error("Video tidak menghasilkan frame. Coba video MP4 dengan codec H.264.")
