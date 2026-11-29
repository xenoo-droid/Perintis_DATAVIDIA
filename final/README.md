# Task 2 — Tim Perintis (Datavidia 11.0)

Klasifikasi jenis fenomena (`Earthquake`, `Explosion`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`) dari 3.180 pasangan citra udara `pre` / `post`.

## Isi folder

```
final/
├── 01_model.ipynb          # citra → embedding → label latih dari cluster + kamus nama → classifier → model/
├── 02_submission.ipynb     # citra → embedding → muat model/ → submission/submission_final.csv (tanpa training)
├── sample_submission.csv   # salinan dari panitia (urutan Id)
├── events.parquet          # hasil clustering B: Id, event_id, kedekatan
├── sub_events.parquet      # pemetaan foto → cluster induk/sub-cluster (cek hash)
├── pca.joblib              # PCA ruang Z milik B (dimuat, tidak di-fit ulang)
├── mean_x.npy              # rata-rata embedding untuk ruang Z
├── weights/dinov2_large/   # bobot DINOv2-L offline: model_state.pt, backbone_config.json
├── model/                  # diisi oleh 01_model.ipynb: model.joblib, pred_train.csv, meta.json
├── submission/             # diisi oleh 02_submission.ipynb: submission_final.csv
├── requirements.txt        # ditulis otomatis oleh 01_model.ipynb
└── README.md
```

Dataset citra tidak disertakan.

## Cara menjalankan

1. **Dataset.** Letakkan folder citra di `Dataset/` (di dalam folder ini) atau `../Dataset/`, berisi `<Id>/pre.jpg` dan `<Id>/post.jpg` (subfolder `Fenomena/` juga dikenali). Jika letaknya lain, tambahkan path relatifnya ke `KANDIDAT_DATA_DIR` di sel Pengaturan kedua notebook.
2. **Bobot.** Notebook berjalan offline dan mencari bobot di `weights/dinov2_large/` secara otomatis. Path lain bisa diisi lewat `WEIGHTS_DIR`.
3. **Library.** Install PyTorch sesuai perangkat terlebih dulu (versi `torch` di `requirements.txt`):
   - GPU NVIDIA: `pip install torch==<versi> --index-url https://download.pytorch.org/whl/cu<versi CUDA>`
   - CPU saja: `pip install torch==<versi> --index-url https://download.pytorch.org/whl/cpu`

   Lalu `pip install -r requirements.txt`. Di server tanpa layar, `opencv-python` dapat diganti `opencv-python-headless` dengan versi yang sama.
4. Jalankan `01_model.ipynb` sampai selesai, lalu `02_submission.ipynb`. Hasil akhir: `submission/submission_final.csv`.

Ekstraksi DINOv2-L (FP32, TTA 8 arah, 6.360 gambar) sebaiknya memakai GPU. Di CPU prosesnya jauh lebih lama.

## Pendekatan

| Bagian | Isi |
|---|---|
| A — Ekstraksi fitur | Preprocessing (mask area hitam, crop bersama, normalisasi warna selektif) lalu embedding DINOv2-L (`vit_large_patch14_dinov2.lvd142m`, Apache-2.0, 308 px), TTA D4 8 arah, FP32 deterministik. |
| B — Cluster & nama kelas | Embedding pre+post → L2 per blok → PCA 64 → dibulatkan 4 desimal → Spectral Clustering K=40. 4 cluster dipecah menjadi sub-cluster, total 46 cluster. Nama kelas ditetapkan per cluster dari pengamatan montase dan ditulis sebagai kamus eksplisit `NAMA_CLUSTER` di `01_model.ipynb`. |
| C — Model akhir | Foto dekat pusat cluster jadi seed → label spreading (kNN 15, alpha 0,2) → StandardScaler → PCA 128 → Logistic Regression (`class_weight="balanced"`, C=1,0). Fitur hanya embedding per foto, tanpa nomor cluster. |

Seed 42 di semua langkah. Urutan Id mengikuti `sample_submission.csv`.

## Reproducibility

- Perangkat: NVIDIA GeForce RTX 4060 Laptop (8 GB), Windows, conda-forge, Python 3.12.7. Versi library yang dipakai tercatat di `requirements.txt`.
- Waktu: `01_model.ipynb` sekitar 1 jam 7 menit (ekstraksi 3.180 pasangan citra), `02_submission.ipynb` sekitar 1 jam 14 menit.
- Bobot DINOv2-L (`weights/dinov2_large/`) berasal dari run Kaggle Tesla T4 (torch 2.11.0, timm 1.0.30, transformers 5.24.1).
- `submission/submission_final.csv` adalah hasil `02_submission.ipynb` dari folder ini dan identik 100% dengan `model/pred_train.csv` dari `01_model.ipynb`.
- Dibandingkan dengan submission_run7 yang dikirim ke leaderboard (dijalankan di Kaggle T4), hasil di folder ini cocok 99,97%: 1 dari 3.180 foto berbeda (Id `c5f7af3881e5`, cluster 33; Hurricane di run7, Fire di sini). Penyebabnya diperkirakan perbedaan GPU dan versi library yang sedikit menggeser embedding. Belum diuji lebih lanjut.

`02_submission.ipynb` mengecek bahwa prediksinya sama 100% dengan prediksi `01_model.ipynb` (`model/pred_train.csv`). Kedua notebook perlu dijalankan di perangkat yang sama: embedding DINOv2 dari CPU atau GPU lain dapat sedikit berbeda, sehingga sebagian kecil prediksi bisa berubah. `01_model.ipynb` mencetak selisih embedding terhadap saat clustering sebagai peringatan.

## Pembagian kerja

- A — Ekstraksi fitur: Hafizh
- B — Cluster & nama kelas: Fahmi
- C — Model akhir & submission: Seno
