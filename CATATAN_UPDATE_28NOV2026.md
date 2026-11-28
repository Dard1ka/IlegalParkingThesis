# Catatan update 28 November 2026 (dari mini PC)

Isi zip ini adalah kode yang berjalan di mini PC per 28 November 2026. Pembandingnya `Thesis_sistem_lengkap_20261111.zip` (sama dengan branch `iter-6`, commit `9afd560`).

## Perubahan kode
- **`backend/processor.py`:** `ILLEGAL_PARKING_SECONDS` 300 → **120** (baris 108). Perubahan ini dibuat 20 Nov sekitar pukul 11.54 dan dipakai pada uji kamera 20–22 Nov. Tidak ada perubahan lain di backend.
- **Dashboard:** lajur waktu 0–6 menit menjadi **0–3 menit**, dengan garis di 1 menit dan 2 menit.
  - `src/components/RuleLane.jsx`: `LANE = { WARN_S: 60, VIOL_S: 120, MAX_S: 180 }`.
  - `src/index.css`: posisi garis dan segmen 33,3333% / 66,6667%.
  - `src/components/AlertSidebar.jsx`: komentar saja.
- **`tools/`:**
  - Baru: `rekam_log_video.py` (28 Nov). Alat uji ini membuat log `.txt` dan screenshot untuk input file video tanpa mengubah backend.
  - Sebelumnya tidak ikut zip: `benchmark_inference.py`, `replay_harness.py`, `compare_runs.py`, `prepare_finetune_dataset.py`, `import_external_dataset.py`, `eval_external.py`, `finetune_colab.ipynb`, dan `README_finetune.md`.

## Perubahan dokumen (28 Nov)
- Teks ambang 300 → 120 detik dan lajur 0–6 → 0–3 menit di `README.md`, `backend/README.md`, `parking-dashboard/README.md`, `PANDUAN_KAMERA_IP.md`, dan `PANDUAN_REMODEL_UI.md`.
- Interval screenshot tetap 300 detik (5 menit), karena itu pengaturan yang berbeda.
- `tools/README_finetune.md` tidak diubah. Dokumen itu mencatat kondisi saat fine-tune Oktober, ketika ambangnya masih 300 detik.

## Model
`best_ft1.onnx`, `best_ft1.pt`, dan `triangle.pt` sama dengan zip 11 Nov. Model kendaraan terakhir diubah 25 Okt.

## Tidak ikut di zip
- `environments/`, `node_modules/`, dan `dist/`.
- `outputs/`: log sesi, screenshot, dan state sesi yang berisi alamat kamera terenkripsi.
- `uploads/`, video input, file `.bak`, dataset, dan zip lain.

## Catatan untuk push
- `.gitignore` mengabaikan `*.pt` dan `*.onnx`. Kalau model mau ikut di-commit, tambahkan paksa:
  ```
  git add -f best_ft1.onnx best_ft1.pt triangle.pt
  ```
- `best_ft1.onnx` berukuran 76,5 MB. Ukuran ini di atas batas peringatan GitHub (50 MB), tetapi masih di bawah batas tolak (100 MB).
- File catatan ini boleh ikut di-commit atau dibuang.
