# Deteksi kantuk dengan YOLOv8s
Paket praktikum memuat data asli untuk tiga split, checkpoint baru yang sudah dilatih, kode Python, dashboard, log pelatihan, hasil evaluasi dan laporan. Jalankan perintah dari folder Praktikum_YOLOv8s.

## Membuka dashboard di Windows
Gunakan Python 3.11 atau 3.12. Pada Command Prompt jalankan:
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Pada Linux/macOS gunakan python3 -m venv .venv dan source .venv/bin/activate. Setelah Streamlit berjalan, buka alamat lokal yang ditampilkan. Dashboard memakai checkpoint terlatih dari hasil/yolov8s_kantuk.pt.

## Mengulang eksperimen
```sh
python latih.py --dataset . --output eksperimen --epochs 12 --imgsz 160 --batch 32 --device cpu
python evaluasi.py --run eksperimen/pelatihan --dataset . --hasil hasil
```
Jika direktori pelatihan sudah terisi, Ultralytics dapat membuat pelatihan2 dan seterusnya. Gunakan direktori yang dicetak saat pelatihan selesai pada argumen --run. Evaluasi menulis model pilihan dan metrik ke --hasil. Untuk eksperimen terpisah gunakan folder hasil baru; dashboard membaca folder hasil di samping app.py. Untuk GPU yang mendukung PyTorch CUDA, gunakan --device 0.

## Data dan arsitektur
Data kntk2 v2 oleh shubhan, lisensi CC BY 4.0. Sumber: https://universe.roboflow.com/shubhan/kntk2/dataset/2 dan https://drive.google.com/drive/folders/108YnLN4O2SafULuRBVA6DCgELVyW8IVs. Citra berasal dari subfolder images setiap split. Anotasi train dan valid ditulis kembali ke format teks YOLO dari cache anotasi masing-masing split. Anotasi test memakai berkas teks asli. Kelas 0 adalah fokus, kelas 1 adalah kantuk.

latih.py membangun YOLO("yolov8s.yaml") dari konfigurasi arsitektur yang terpasang bersama Ultralytics. Bobot dimulai dari inisialisasi acak. Model belajar dari train, dengan validasi per epoch pada valid. Ultralytics memilih best.pt menurut mAP50–95 validasi. Log asli tersimpan pada hasil/riwayat.csv. Seluruh evaluasi dan dashboard menggunakan salinan best.pt yang sama. Berkas hasil/model.json mencantumkan sidik SHA-256 checkpoint, ukuran masukan, epoch dan ambang.

## Evaluasi
evaluasi.py memilih ambang yang memaksimalkan F1 makro pada validasi (grid 0,01–0,95). Skor minimum 0,001 dan NMS IoU 0,70 digunakan untuk membentuk daftar kandidat. Pada evaluasi test, kotak dipasangkan satu-ke-satu berdasarkan kelas dan IoU, berurutan menurut confidence. TP/FP/FN, precision, recall dan F1 pada tabel dihitung pada ambang terpilih dan IoU 0,50. AP diinterpolasi pada 101 tingkat recall. AP50–95 meliputi 10 ambang IoU dari 0,50 hingga 0,95. Metrik test dihitung oleh metrik.py; kurva validasi per epoch berasal dari validator bawaan Ultralytics.

Dashboard menyediakan contoh data uji dengan prediksi dan anotasi berdampingan, unggahan gambar, foto kamera, serta unggahan video dengan hasil CSV per frame. Ambang dapat diubah untuk eksperimen visual. Tabel evaluasi tersimpan menggunakan ambang validasi. Kamera mengambil foto tunggal. Deteksi per frame belum mengukur durasi suatu episode kantuk.
