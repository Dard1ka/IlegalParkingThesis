# Fine-tune `best.pt`: pickup hijau (input3) dan buggy oranye (input1)

Panduan ini menjelaskan cara melatih ulang model kendaraan supaya dua kendaraan yang sekarang **tidak
terdeteksi** ikut terdeteksi:

- **pickup hijau bermuatan** di input3, kotak `[819,332,1016,530]`, kelas **truck**;
- **buggy/UTV oranye** di input1, kotak `[857,401,1062,509]` tanpa tiang bendera, kelas **car**.

Prosesnya: ekstrak frame, review label oleh manusia, latih di Google Colab, evaluasi, lalu deploy di mini PC.

| File | Isi |
|---|---|
| `tools/prepare_finetune_dataset.py` | `extract`: mengambil frame, membuat pre-label, dan menyiapkan bahan review. `check` / `pack`: memeriksa dan mengemas dataset. `compare`: membandingkan model lama dan baru di mini PC. |
| `tools/import_external_dataset.py` | Opsional: memasukkan dataset publik (pickup tampak belakang) ke split train `finetune_data`, termasuk melengkapi labelnya; `--holdout` membuat uji eksternal `finetune_ext_test\`. Lihat bagian 10. |
| `tools/eval_external.py` | Uji eksternal pickup/truk tampak depan & belakang (kriteria E): `check`, `views`, `eval`, `pack`. Lihat bagian 10. |
| `tools/finetune_colab.ipynb` | Notebook Colab (T4) untuk menggabungkan dataset dengan FD_FOCUS, fine-tune, evaluasi A/B/C, dan export ONNX. |
| `tools/README_finetune.md` | Dokumen ini. |

**Yang TIDAK berubah:**
- setelan aplikasi: imgsz 960, conf 0,25, iou 0,5, tracker `botsort.yaml`;
- ambang 60 s / 300 s;
- cara durasi parkir dihitung, termasuk perhitungan waktu mode kamera;
- kode `backend/`.

Model baru disimpan **di samping** model lama (`best_ft1.pt` / `best_ft1.onnx`). Model baru baru dipakai
aplikasi setelah Anda menyetujuinya (langkah 7). Mengganti model mengubah hasil deteksi, jadi semua angka
tesis yang diukur dengan model lama harus diukur ulang dan dilaporkan terpisah.

---

## 0. Alur singkat

| # | Langkah | Di mana | Perintah / sel | Waktu |
|---|---|---|---|---|
| 1 | Ekstrak frame + pre-label | mini PC | `extract` | ±11 menit |
| 2 | Review label oleh manusia | mini PC / laptop | labelImg + `review\ANTREAN_REVIEW.txt` | ±3–4 jam |
| 3 | Periksa dan kemas | mini PC | `check`, `pack` | <1 menit |
| 4 | Latih + evaluasi A/B | Google Colab T4 | sel 1–7 | ±2–4 jam (belum diukur) |
| 5 | Uji held-out (C), **sekali** | Colab | sel 8 | ±10 menit |
| 6 | Export ONNX, unduh | Colab | sel 9 | ±2 menit |
| 7 | Perbandingan lokal + kriteria D | mini PC | `compare`, harness | ±6 menit + ±4 menit/video |
| 8 | Deploy (setelah disetujui) | mini PC | `start_minipc.bat` | – |

Opsional, di antara langkah 2 dan 3: tambah pickup tampak belakang dari dataset publik ke split train
(bagian 10). Langkah ini memerlukan review tambahan ±1–2 menit per gambar.

Semua perintah lokal dijalankan dari root project, di environment aplikasi:

```bat
cd C:\Users\user\Documents\Thesis
environments\Thesis\Scripts\activate.bat
```

Jangan menjalankan `extract` atau `compare` saat aplikasi deteksi sedang jalan. Keduanya memakai CPU yang
sama, sehingga hasil keduanya menjadi lambat.

---

## 1. Ekstrak frame dan pre-label

```bat
python tools\prepare_finetune_dataset.py extract --dry-run
python tools\prepare_finetune_dataset.py extract
```

`--dry-run` hanya menampilkan rencana dan perkiraan waktu. Perintah kedua mengisi folder
`finetune_data\` di root project (±200 MB).

**Rencana frame** (detik video; dikunci di kode, cetak dengan `extract --dump-plan`):

| Split | Sumber | Detik, langkah | Frame | Pre-label |
|---|---|---|---|---|
| train | input1, input3 | 1–148, tiap 3 s | 100 | ya |
| jeda | input1, input3 | 151–179 | 0 | – (≥ 30 s antar split, dicek kode) |
| val | input1, input3 | 180–325, tiap 5 s | 60 | ya |
| test (held-out) | input4 | 1–326, tiap 5 s | 66 | **tidak**, dilabel dari nol |
| test (held-out) | input2 | 1–18, tiap 1 s | 18 | **tidak**, dilabel dari nol |

Rencana yang memakai input2/input4 di luar test, atau yang jedanya kurang dari 30 s, ditolak dengan pesan
`KEBOCORAN`.

**Yang dilakukan tool:**
- **Pre-label hanya dengan `best.onnx`** (atau `best.pt` bila onnxruntime tidak ada). Setelannya
  imgsz 1280, conf 0,10, iou 0,5. Tidak ada model lain yang dipakai atau diunduh (`YOLO_OFFLINE`).
  - Kotak dengan conf ≥ 0,25 masuk label.
  - Kotak 0,10–0,25 hanya menjadi kandidat di preview dan `candidates.csv`.
- **Duplikat lintas kelas** dibuang. Contohnya Innova car + truck, atau L300: dua kotak beda kelas dengan
  IoU ≥ 0,80, dan yang conf-nya tertinggi yang tetap.
- **Potongan bersarang** dibuang. Syaratnya: kotak car/bus/truck ≥ 85 % di dalam kotak lain, ≥ 2 sisinya
  berimpit dengan kotak besar (selisih ≤ maks(5 px, 6 %)), dan conf-nya lebih rendah. Contohnya separuh
  sedan input1 di t001 dan t073.
- **Kotak bersarang yang lain tidak dibuang**, hanya ditandai `BERSARANG?`. Contohnya mobil di balik SUV
  atau di balik buggy.
- **Kotak manual** pickup/buggy digeser per frame dengan template matching. Kotak model yang menumpuknya
  (IoU ≥ 0,45) diganti hanya bila kendaraan manual tidak tertutup. Saat tertutup (`CEK OKLUSI`), kotak
  model itu kemungkinan kendaraan yang lewat, jadi tetap ada.
- **Satu kelas per kendaraan diam** (train + val per video), dengan suara berbobot conf. Suara yang hampir
  seri ditandai `RAGU` untuk reviewer.
- **Tidak ada kendaraan yang dibuang diam-diam.** Setiap kotak yang dibuang tercatat di
  `review\dihapus.csv`, digambar abu-abu di preview, dan masuk antrean review. Kotak yang mungkin
  kendaraan lewat diberi prioritas 1:
  - `diganti_manual_beda`;
  - `potongan_dihapus`;
  - `kandidat_tumpang_lewat` (prioritas 2).

  Kandidat lemah yang muncul di tempat yang sama di ≥ 3 frame lain (`?! DIAM`) diberi prioritas 1 untuk
  ditambahkan. Contohnya motor jauh dan SUV input1.

**Hemat RAM, bisa dilanjutkan, tulis atomik:**
- Hanya satu frame di memori.
- Setiap file ditulis ke file sementara lalu di-rename.
- Bila terputus (Ctrl+C, listrik), jalankan perintah yang sama lagi. Frame yang sudah punya gambar dan
  `_cache\<frame>.json` dilewati.
- Menjalankan `extract` lagi selalu aman. Label yang sudah diubah reviewer tidak pernah ditimpa: tool
  membandingkannya dengan `review\prelabel_sha1.csv`. `--force` menyalin label lama ke `backup\` dulu.

**Waktu di mini PC i5-2400S** (diukur 15-10-2026 pada uji `--limit 3`):

| Bagian | Waktu |
|---|---|
| Inferensi `best.onnx` imgsz 1280 | 3,3 s/frame (frame pertama ±8 s) |
| Decode + tulis gambar | 0,21–0,25 s/frame |
| Tahap 2 (label, preview, antrean) | ±0,1 s/frame |
| **Total rencana penuh** (160 frame pre-label + 84 frame test) | **±10–11 menit** |

Dengan `best.pt` (tanpa onnxruntime) waktunya ±16 menit.

**Uji kecil** (2 frame per segmen, folder terpisah, ±1 menit):

```bat
python tools\prepare_finetune_dataset.py extract --limit 2 --out C:\temp\ft_uji
```

**Isi `finetune_data\`:**

| Path | Isi |
|---|---|
| `images\{train,val,test}\` | Gambar latih. |
| `labels\{train,val,test}\` | Label YOLO: `kelas cx cy w h` ternormalisasi; 0 motorcycle, 1 car, 2 bus, 3 truck. |
| `data.yaml`, `classes.txt` | Konfigurasi dataset dan daftar kelas. |
| `manifest.csv` | Satu baris per frame: video, detik, nomor frame, model, status label. |
| `manual_boxes.csv` | Kotak pickup/buggy per frame, skor template, status. |
| `review\PANDUAN_REVIEW.txt` | Apa yang diperiksa dan di alat apa. |
| `review\ANTREAN_REVIEW.txt`, `review\review_queue.csv` | Frame yang wajib diperiksa + tindakannya. |
| `review\preview\` | Gambar bertanda. |
| `review\candidates.csv`, `review\dihapus.csv`, `review\prelabel_raw.jsonl` | Jejak semua keputusan otomatis. |

`finetune_data/` belum ada di `.dockerignore`; tambahkan bila Anda mem-build image Docker.

---

## 2. Review oleh manusia

Baca `finetune_data\review\PANDUAN_REVIEW.txt`. Ringkasnya:

**Alat (gratis):**
- **labelImg 1.8.6** untuk mengedit label. labelImg crash di Python ≥ 3.10, dan mini PC hanya punya
  Python 3.11, jadi pasang Python 3.9 dulu:
  ```bat
  py -3.9 -m venv C:\labelimg_env
  C:\labelimg_env\Scripts\pip install labelImg==1.8.6
  C:\labelimg_env\Scripts\labelImg.exe "C:\Users\user\Documents\Thesis\finetune_data\images\train" "C:\Users\user\Documents\Thesis\finetune_data\classes.txt" "C:\Users\user\Documents\Thesis\finetune_data\labels\train"
  ```
  Ulangi untuk `val` dan `test`.
- **makesense.ai** di browser, bila tidak ingin memasang apa pun (alternatif).
- **Photos** Windows untuk melihat `review\preview\`.
- **Notepad** untuk `review\ANTREAN_REVIEW.txt`.

**Urutan kerja:**
1. Kerjakan prioritas 1, lalu prioritas 2.
2. Lihat semua frame lain sekali.
3. Untuk split **test** (input2, input4): gambar semua kendaraan dari nol, tanpa melihat deteksi model.

**Konvensi kelas:**
- **car**: sedan, SUV, MPV, van penumpang, buggy.
- **truck**: pickup bak terbuka/berkerangka (L300, Carry), truk.
- **bus**: ikuti FD_FOCUS.

Kendaraan yang sama harus berkelas sama di semua frame.

Perkiraan waktu: train + val ±1,5–2 jam, test ±1,5–2 jam.

---

## 3. Periksa dan kemas

```bat
python tools\prepare_finetune_dataset.py check
python tools\prepare_finetune_dataset.py pack
```

`check` menolak (ERROR):
- `classes.txt` yang berubah;
- baris label rusak;
- frame tanpa label;
- frame video holdout di luar test.

`check` juga memberi PERINGATAN untuk:
- kotak ganda (IoU ≥ 0,70) atau bersarang;
- kotak sangat kecil;
- kotak pickup/buggy yang hilang atau berganti kelas;
- kendaraan diam yang kelasnya tidak konsisten antar-frame;
- file `.tmp` sisa run yang terputus;
- gambar yang tidak ada di `manifest.csv`. Gambar `ext_*` dari dataset publik (bagian 10) yang tercatat di
  `review\external_review.csv` diringkas jadi satu peringatan (normal) dan tidak ikut pemeriksaan kendaraan diam;
  gambar `ext_*` di val/test = ERROR kebocoran.

Laporan lengkapnya ada di `review\check_report.txt`.

`pack` menjalankan `check`, lalu membuat `finetune_data.zip` (±120 MB). Unggah ke Google Drive
`MyDrive/FT_PARKIR/finetune_data.zip`, bersama `best.pt` (`MyDrive/FT_PARKIR/best.pt`).

---

## 4. Pelatihan di Google Colab

1. Buka https://colab.research.google.com > *File > Upload notebook* > `tools\finetune_colab.ipynb`.
2. *Runtime > Change runtime type > T4 GPU*.
3. Jalankan sel 1–7 berurutan:

| Sel | Isi |
|---|---|
| 1 | Mount Drive, pasang `ultralytics==8.4.36` (versi pelatihan best.pt) dan `onnx==1.18.0`. |
| 3 | Ekstrak zip (menolak dataset yang `check`-nya masih ERROR), cek sha256 `best.pt` (`20b4133d…`), baca `MyDrive/FD_FOCUS/data.yaml`. |
| 4 | Cek kebocoran: gambar FD_FOCUS yang mirip frame input1–4 (dHash). Catat hasilnya untuk tesis. |
| 5 | Gabungkan **≤ 3000 gambar FD_FOCUS train** (seed 0, anti-lupa) dengan frame baru yang diulang k kali (±10 % per epoch). Val = FD_FOCUS val + val baru. |
| 6 | Fine-tune dari `best.pt` (resep di bawah). |
| 7 | mAP FD_FOCUS val dan val baru (imgsz 1280 dan 960) + kendaraan target di setelan aplikasi. Mencetak **A** dan **B** LOLOS/GAGAL. |

Resep fine-tune (sel 6):
- `imgsz=1280`, `epochs=30`, `patience=10`, `batch=4`;
- `optimizer=SGD`, `lr0=0.001`, `lrf=0.01`, `momentum=0.937`, `weight_decay=5e-4`;
- `warmup_epochs=1`, `warmup_bias_lr=0.0`;
- `freeze=10` (backbone s.d. SPPF beku);
- `mosaic=0.5`, `close_mosaic=10`, augmentasi sama dengan stage 2;
- `amp=True`. Cek AMP dimatikan karena cek itu mengunduh model.

Bila waktu epoch pertama > 12 menit, isi `REPLAY_MAX=1500, EPOCHS=20` di sel 2. Bila runtime putus,
gunakan sel 6b (resume).

4. Putuskan A dan B. Bila gagal:
   - A gagal: turunkan lr0 atau naikkan `REPLAY_MAX`;
   - B gagal: `FREEZE = 0`, `LR0 = 0.0005`;

   lalu latih ulang. Jangan menyentuh sel 8 sebelum model akhir dipilih.
5. **Sel 8, sekali saja:** perbandingan lama vs baru pada frame held-out (test input2 + input4). Isinya:
   - mAP test;
   - jumlah deteksi per kelas (total dan per video) vs label;
   - recall, kelas benar, FP/frame, duplikat/frame;
   - kotak yang hilang/baru, dengan gambar berdampingan di `FT_PARKIR/banding_lama_vs_baru/`;
   - ringkasan dua kendaraan target.

   Sel ini mencetak **C** LOLOS/GAGAL.
6. **Sel 9:** simpan `best_ft1.pt`, export `best_ft1.onnx` (`dynamic=True, imgsz=960, simplify=False`, sama
   dengan `SETUP.md`), dan `best_ft1_info.json` (sha256, resep, jumlah data, hasil cek kebocoran). Unduh
   ketiganya dari Drive ke root project.

Waktu (belum diukur):
- stage 2 tercatat ±365 s/epoch dengan seluruh FD_FOCUS train;
- dengan replay ≤ 3000 dan freeze 10, perkiraan ±4–7 menit/epoch, ≤ 30 epoch → ±2–4 jam;
- ditambah ±15–30 menit untuk menyalin data dari Drive dan cek kebocoran.

---

## 5. Kriteria penerimaan

Kriteria ini ditetapkan **sebelum** melihat hasil test.

| | Kriteria | Data | Dinilai |
|---|---|---|---|
| A | mAP50-95 turun ≤ 0,010 dan AP50 tiap kelas turun ≤ 0,02 | FD_FOCUS val, imgsz 1280 | sel 7, boleh berulang |
| B | pickup terdeteksi **sebagai truck** dan buggy **sebagai car** di ≥ 80 % frame | val baru (in-sample), setelan aplikasi | sel 7, boleh berulang |
| C | recall turun ≤ 0,02; FP/frame naik ≤ 0,10; duplikat/frame tidak naik | test held-out, setelan aplikasi | sel 8, **sekali** |
| D | Perilaku sistem tetap untuk kendaraan yang sudah benar (lihat aturan di bawah) | harness replay lokal, input2/input4 (+ input1/input3 in-sample) | **sekali** |
| E | Pickup/truk **tampak depan dan belakang**: "terdeteksi sebagai truck" tiap pandangan baru ≥ lama − 0,02, rata-rata kedua pandangan naik, recall semua kendaraan turun ≤ 0,02, FP/frame naik ≤ 0,10. Target informatif ≥ 0,80 per pandangan | uji eksternal `finetune_ext_test` (kamera publik yang tidak pernah dilatih), setelan aplikasi | sel 8b / `eval_external.py eval`, **sekali** |

Aturan kriteria D, untuk setiap kendaraan acuan yang sudah benar dengan model lama:
- status pertama warning/aman/pelanggaran bergeser ±1 tick paling banyak;
- kendaraan yang dulu aman tidak menjadi ILEGAL;
- jumlah tick terlihat tidak turun lebih dari 3;
- tidak terpecah menjadi lebih banyak LID;
- record baru di luar acuan yang terlihat ≥ 15 tick diperiksa: bila bukan kendaraan, D gagal.

Catatan:
- Bukti B untuk buggy lemah: hanya ±10 frame val parkir (180–225 s).
- Bila C atau D gagal, model **ditolak** dan aplikasi tetap memakai `best.pt` / `best.onnx`. Jangan melatih
  ulang sambil melihat test.

**Kriteria D** memakai harness replay headless (`tools\replay_harness.py`). Harness ini menjalankan
`VideoProcessor` asli tanpa mengubah kode backend (tanpa FastAPI dan TTS) dan mencatat alert dashboard di
setiap tick; `tools\compare_runs.py` membandingkan dua rekaman. Hentikan backend dulu supaya CPU tidak terbagi
(satu putaran video 330 detik ≈ 3,5 menit di mini PC).

Contoh perintah:

```bat
python tools\replay_harness.py --video input4.mp4 --model best.onnx     --out outputs\harness\lama_input4.json
python tools\replay_harness.py --video input4.mp4 --model best_ft1.onnx --out outputs\harness\baru_input4.json
python tools\compare_runs.py outputs\harness\lama_input4.json outputs\harness\baru_input4.json --parked LID-01 LID-02 LID-03
```

`--parked` = LID kendaraan yang benar-benar parkir pada rekaman lama (input4: LID-01 LID-02 LID-03;
input1: LID-02 LID-03 LID-04; input3: LID-01 LID-02). Tambahkan `--frames-every 5` pada harness untuk
menyimpan frame hasil backend sebagai bukti visual.

Kedua rekaman wajib memakai kode backend yang sama. Ulangi untuk input2 (bersih), lalu input1 dan input3
(dilaporkan in-sample).

Nilai acuan model lama (tick k = detik video 2(k−1)):

| Video | Kendaraan | Perilaku acuan |
|---|---|---|
| input4 | SUV | aman di tick 31 |
| input4 | van | warning 31 → pelanggaran 151 |
| input4 | L300 | warning 33 → pelanggaran 153 |
| input1 | SUV | aman 31 |
| input1 | motor | warning 31 → pelanggaran 152 |
| input1 | sedan | warning 33 → pelanggaran 153 |
| input3 | SUV perak | aman 31 |
| input3 | SUV gelap | warning 31 → pelanggaran 151 |

Harapan baru (in-sample), bila B lolos:
- pickup: warning ±31, pelanggaran ±151;
- buggy: warning ±31, tanpa pelanggaran (pergi ±228 s).

---

## 6. Perbandingan lokal (dan cara mengulanginya)

Setelah `best_ft1.onnx` ada di root project:

```bat
python tools\prepare_finetune_dataset.py compare --old best.onnx --new best_ft1.onnx
python tools\prepare_finetune_dataset.py compare --old best_ft1.pt --new best_ft1.onnx --splits test
```

**Perintah pertama** membandingkan model lama dan baru dengan setelan aplikasi (imgsz 960, conf 0,25,
iou 0,5; deteksi saja, tanpa tracker) pada 60 frame val dan 84 frame test. Hasilnya:
- jumlah kotak per kelas;
- recall, kelas benar, FP/frame, duplikat/frame (dihitung terhadap label yang sudah direview);
- deteksi pickup/buggy (frame val, **in-sample**).

Perkiraan ±6 menit. Hasil disimpan di `finetune_data\compare\best_onnx_vs_best_ft1_onnx\`:

| File | Isi |
|---|---|
| `ringkasan.txt` | Ringkasan per split dan per model. |
| `per_frame.csv` | Satu baris per frame. |
| `berbeda\*.jpg` | Gambar lama \| baru berdampingan; kotak putih putus-putus = label. |

**Perintah kedua** memeriksa export ONNX. Hasil yang diharapkan adalah *Frame dengan deteksi berbeda: 0*,
seperti `best.pt` vs `best.onnx` pada uji 15-10-2026.

**Mengulang perbandingan:**
- **Lokal:** jalankan ulang perintah `compare` yang sama. Hasilnya deterministik, dan laporan lama ditimpa.
  `--limit 2` untuk uji cepat; `--report-dir` untuk menyimpan di folder lain.
- **Colab:** di sesi baru jalankan sel 1, 2, 3, lalu sel 8. `NEW_W` otomatis memakai
  `FT_PARKIR/best_ft1.pt`; ganti `OLD_W` / `NEW_W` di baris pertama sel 8 untuk model lain. Ingat:
  hasil test yang dilihat berulang kali tidak boleh dipakai untuk memilih model.
- **Kriteria D:** perintah harness di langkah 5. Kedua model harus memakai kode backend yang sama.

---

## 7. Deploy di mini PC

**Hanya setelah A–D lolos dan Anda menyetujui pergantian model.**

### Langkah 1 — Salin dan uji

1. Salin `best_ft1.pt` dan `best_ft1.onnx` dari Drive ke `C:\Users\user\Documents\Thesis\`.
   Sebaiknya export ulang ONNX di mesin ini dengan perintah `SETUP.md`:
   ```bat
   python -c "from ultralytics import YOLO; YOLO('best_ft1.pt').export(format='onnx', dynamic=True, imgsz=960, simplify=False)"
   ```
2. Uji kecepatan. Arsitekturnya sama, jadi harapannya ±1,15 s per tick seperti `best.onnx`:
   ```bat
   python tools\benchmark_inference.py --model best.onnx --model best_ft1.onnx --sizes 960
   ```

### Mengapa variabel environment / default di kode saja tidak cukup

`start_minipc.bat` **selalu** mengisi `PARKING_VEHICLE_MODEL`, dan nilai itu menimpa default di
`backend\processor.py` maupun nilai yang Anda set sebelum menjalankan bat. Sampai 25-10-2026 bat memaksa
`best.onnx` (model lama) selama onnxruntime terpasang. Akibatnya mengganti default di `processor.py` ke
`best_ft1.pt` tidak berpengaruh: mini PC tetap memakai model lama dan pickup input3 tetap tidak terdeteksi,
padahal model yang sama mendeteksinya (diuji 25-10-2026: backend sekarang dan backend lama, tick step 1
dan 2, `best_ft1` di mini PC ini → pickup hijau = truck, pelanggaran ±302 s).

- Jendela backend mewarisi nilai yang berlaku saat baris `start "Backend ..."` dijalankan.
- Path model yang salah tidak menghentikan backend. Backend mencetak
  `[CONFIG] PARKING_VEHICLE_MODEL='...' tidak ditemukan, pakai default '...'.` lalu diam-diam memakai
  model default. Karena itu bat sekarang memeriksa filenya dan berhenti dengan pesan bila tidak ada.

### Pilihan A (dipakai sejak 25-10-2026): dua baris di `start_minipc.bat`

File model lama tetap utuh dan perubahannya mudah dibalik. Di awal bagian Konfigurasi:

```bat
set MODEL_PT=best_ft1.pt
set MODEL_ONNX=best_ft1.onnx
```

Versi ONNX dipakai bila onnxruntime terpasang dan filenya ada; selain itu versi `.pt`. `best_ft1.onnx`
dan `best_ft1.pt` identik (0 dari 84 frame test berbeda, `outputs\compare_ft1_pt_vs_onnx\`).

**Kembali ke model lama:** isi `MODEL_PT=best.pt` dan `MODEL_ONNX=best.onnx`.

### Pilihan B: ganti file setelah dicadangkan

`start_minipc.bat` tidak diubah:

```bat
ren best.pt best_stage2.pt
ren best.onnx best_stage2.onnx
copy best_ft1.pt best.pt
copy best_ft1.onnx best.onnx
```

Kekurangannya:
- Nama `best.*` tidak lagi menunjukkan model mana yang dipakai.
- Hash `best.pt` berubah. Sel 3 notebook dan `best_ft1_info.json` mengacu ke model lama, yang kini
  bernama `best_stage2.pt`.
- `compare --old best.onnx` membandingkan model baru dengan dirinya sendiri; pakai `--old best_stage2.onnx`.

**Kembali ke model lama:** hapus salinan `best.pt` / `best.onnx` (model baru tetap ada sebagai
`best_ft1.*`), lalu `ren best_stage2.pt best.pt` dan `ren best_stage2.onnx best.onnx`.

### Tanpa bat dan Docker

**Tanpa bat:** urutan variabel menentukan model. Set di jendela yang sama **sebelum** uvicorn dijalankan:

```bat
set PARKING_VEHICLE_MODEL=best_ft1.onnx
python tools\disable_quickedit.py uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

**Docker:** image hanya mendukung `.pt`. Isi `PARKING_VEHICLE_MODEL=best_ft1.pt` di `docker\.env`.

### Verifikasi setelah start

Di jendela "Backend - Illegal Parking" harus muncul:

```
[CONFIG] Model kendaraan : best_ft1.onnx (imgsz 960)
```

Bila yang muncul `best.pt` atau `best.onnx`, model baru **tidak** dipakai.

---

## 8. Pengungkapan kebocoran data (teks untuk tesis)

**Fakta yang wajib dilaporkan:**
- Frame latih berasal dari dua video yang juga dipakai untuk evaluasi sistem (input1, input3).
- input2 dan input4 tidak pernah dipakai melatih atau memilih model.
- Val (input1/input3 detik 180–325) adalah *same-scene validation*. Val juga dibuat dari pre-label model
  lama, sehingga angkanya sedikit condong ke model lama. Test dilabel dari nol.
- Hasil sel 4 (gambar FD_FOCUS yang mirip frame input1–4) harus dilaporkan. Setiap hit diperiksa.
- Sha256 `best.pt` dan `best_ft1.pt` dicatat dari `best_ft1_info.json`.
- **Review label dibantu asisten AI (17-10-2026).** Label train/val (koreksi pre-label), label test input2/input4
  (dari nol, tanpa deteksi model), dan label dataset publik direview oleh agen Claude: registry kendaraan diam per
  video, kotak diukur pada crop bergrid, lalu diverifikasi agen kedua sebelum ditulis. Label asli tersimpan di
  `finetune_data\backup\ai_review_<tanggal>\`. Peneliti wajib memeriksa ulang (minimal sampel acak + semua frame test)
  dan menyebutkannya di metodologi. Keputusan konvensi yang diambil: kotak motor = motor + pengendara (pre-label
  best.pt tidak konsisten; cocokkan dengan FD_FOCUS), SUV/MPV = car, semua pickup (termasuk double-cab) = truck.

**Metodologi** (usulan):

> Model kendaraan best.pt (YOLO11m, hasil pelatihan dua tahap pada dataset FD_FOCUS) di-fine-tune satu
> tahap lagi untuk dua kendaraan yang tidak terdeteksi pada video uji, yaitu pickup bermuatan tampak
> belakang dan buggy/UTV. Karena data kendaraan sejenis di luar video uji tidak tersedia, frame latih
> diambil dari dua video uji (input1 dan input3) dengan aturan berikut:
> (1) hanya detik 1–150 yang dipakai sebagai data latih, detik 151–179 dibuang sebagai jeda, dan detik
> 180–325 hanya dipakai sebagai data validasi;
> (2) video input2 dan input4 tidak dipakai dalam pelatihan maupun pemilihan model dan menjadi data uji;
> (3) label data latih dan validasi dibuat semi-otomatis — kotak awal dari best.pt sendiri (conf ≥ 0,25,
> kotak ganda lintas kelas dan potongan kendaraan dihapus), kotak kedua kendaraan yang terlewat digambar
> manual, kotak bersarang dan kandidat lemah di posisi kendaraan diam ditandai untuk diperiksa manual,
> lalu setiap frame diperiksa manual;
> (4) label data uji dibuat manual sepenuhnya tanpa bantuan model.
>
> Untuk mencegah model melupakan data lama, pelatihan memakai campuran gambar FD_FOCUS dan frame baru, dan
> performanya diukur ulang pada validasi FD_FOCUS. Kriteria penerimaan ditetapkan sebelum data uji
> dievaluasi, dan data uji dievaluasi satu kali pada model akhir.

**Keterbatasan** (usulan):

> Kamera pada input1 dan input3 statis dan kendaraan target diam, sehingga frame validasi detik 180–325
> sangat mirip dengan frame latih. Akurasi pickup dan buggy pada data tersebut menunjukkan bahwa model
> mengenali kendaraan yang sama di adegan yang sama, bukan kemampuan generalisasi. Hasil sistem
> (warning/pelanggaran) pada input1 dan input3 dengan model hasil fine-tune dilaporkan terpisah sebagai
> hasil in-sample; evaluasi yang tidak bias hanya pada input2 dan input4.
>
> Pemilihan kelas pickup = truck mempertimbangkan deteksi L300 pada input4 (data uji). Label validasi
> berasal dari pre-label model lama yang diperiksa manual, sehingga angka validasi dapat sedikit condong ke
> model lama. Kendaraan latar yang ikut dilabel dapat menambah record pada mode ROI otomatis.
> [Isi hasil sel 4: "Pemeriksaan kemiripan gambar (dHash, Hamming ≤ 6) antara FD_FOCUS dan frame
> input1–4 menemukan N gambar mirip; ..."]

Bila memungkinkan, rekam satu klip pendek berisi pickup atau buggy serupa di lokasi lain. Klip itu
satu-satunya uji independen untuk perbaikan ini.

---

## 9. Masalah umum

| Gejala | Penyebab / solusi |
|---|---|
| `[PLAN] Rencana berbeda dengan isi folder` | Folder sudah berisi frame dari rencana dengan split lain. Pakai `--out` folder baru; jangan mencampur split. |
| `[MODEL] Kelas ... harus ...` | Model bukan model 4 kelas aplikasi (motorcycle, car, bus, truck). |
| labelImg langsung tertutup saat menggambar/zoom | labelImg dijalankan dengan Python ≥ 3.10; pakai venv Python 3.9. |
| `check`: `kelas [...] != [...]` | Kelas baru diketik di labelImg. Kembalikan `labels\<split>\classes.txt` ke 4 baris semula dan perbaiki kotak yang memakai kelas ke-5. |
| `check`: `belum ada file label` di test | Frame test belum dilabel. Semua frame test berisi kendaraan. |
| Sel 3: `ERROR > 0` | Zip dibuat dengan `pack --ignore-errors`; perbaiki lalu `pack` ulang. |
| Epoch > 12 menit | `REPLAY_MAX = 1500`, `EPOCHS = 20` (sel 2), jalankan sel 2, 5, 6. |
| Colab putus saat sel 6 | Sel 1, 2, 3, 5, lalu 6b (resume dari `last.pt`). |
| Backend mencetak `best.pt` / `best.onnx` padahal sudah diganti | Baris `set MODEL_PT=` / `set MODEL_ONNX=` di `start_minipc.bat` belum diubah; mengganti default di `processor.py` saja tidak cukup (lihat langkah 7). |
| Impor: `[PETA] Kelas sumber tanpa aturan peta` | Dataset memakai nama kelas yang tidak ada di tabel preset. Tool tidak menebak: tambahkan `--map "nama=kelas"` (bagian 10). |
| Impor: `[KELAS] Label memakai id kelas ...` | `--classes` kurang atau urutannya salah. Cocokkan dengan README dataset. |
| Impor: `AKAN DIIMPOR 0` padahal belum pernah impor | Lihat baris `dilewati` di ringkasan dan `review\external_filter_<sumber>.csv`. Bila hampir semua tersaring dHash pada kamera statis, coba `--dedupe-with-labels`. |

---

## 10. Data tambahan dari dataset publik (opsional)

Frame latih input1/input3 hanya berisi **satu** pickup bermuatan tampak belakang. Dataset publik di bawah
ini berisi pickup tampak belakang dari kamera dan lokasi lain. Masalahnya, semuanya hanya memberi kotak
pada pickup (atau pada kelasnya sendiri). **Kendaraan lain di gambar harus dilengkapi** sebelum dipakai
melatih. Kalau tidak, model belajar bahwa mobil dan motor di gambar itu adalah latar belakang.

`tools\import_external_dataset.py` memasukkan dataset hasil unduhan ke `finetune_data\images\train` dan
`labels\train` dengan nama `ext_<sumber>_<nama asli>.jpg`. Hasilnya lolos `check` dan bisa langsung di-`pack`.

- Tool ini **tidak mengunduh apa pun** dan **tidak membuat akun**. Unduh sendiri, lalu tunjuk folder hasil
  ekstraknya.
- Tool ini **tidak menimpa dan tidak menghapus** file yang sudah ada.
- `finetune_data\` harus sudah dibuat oleh `extract` (langkah 1).

### Sumber yang sudah diverifikasi

| Preset | Sumber | Isi | Lisensi / syarat | Sitasi |
|---|---|---|---|---|
| `thai_tr1` | Thai Vehicle Classification Dataset (TR1): https://github.com/bipulneupane/Thai-Vehicle-Classification-Dataset (zip lewat link Google Drive di README repo) | 23 kamera pengawas lalu lintas di Thailand; kelas car, bus, taxi, bike, pickup, truck, trailer; label YOLO | Repo tidak punya file lisensi. Syarat di README: sebutkan dan sitasi artikel | Neupane, B., Horanont, T., & Aryal, J. (2022). Real-Time Vehicle Classification and Tracking Using a Transfer Learning-Improved Deep Learning Network. *Sensors*, 22(10), 3813. doi:10.3390/s22103813 |
| `pickup_bus` | https://universe.roboflow.com/bus-hclqm/pick-up-5fvx2 | kelas `Pick-up` | CC BY 4.0 | BibTeX di halaman dataset (Roboflow Universe) + tanggal akses |
| `pickup_overload` | https://universe.roboflow.com/savingwaternows-workspace/pickup-overload-detection-hvdbt | `pickup_empty`, `pickup_loaded`, `pickup_overload` | CC BY 4.0 | idem |
| `golongan` | https://universe.roboflow.com/golongan/golongan-moa0d | golongan kendaraan Indonesia (MOTOR, MOBIL, PICK UP, TRUK …) | CC BY 4.0 | idem |
| `indonesia_vehicles` | https://universe.roboflow.com/shaffan-madanny/indonesia-vehicles | golongan `1_` … `8_` | CC BY 4.0 | idem |

Isi kolom ini juga ditulis tool ke `finetune_data\review\external_sources.csv`, bersama folder asal,
perintah yang dipakai, dan jumlah gambar per sumber.

**Peta kelas** (berdasarkan **nama** kelas, bukan id; cetak lengkap dengan `--list-presets`):

| Preset | Pemetaan |
|---|---|
| `thai_tr1` | car, taxi → car · bike → motorcycle (**review**: bisa sepeda) · bus → bus · pickup, truck, trailer → truck · hanya file `camXX_*` (file lain = gambar bus dari dataset lain, dilewati) |
| `pickup_bus` | Pick-up → truck |
| `pickup_overload` | pickup_empty / loaded / overload → truck · `Pickup-Overload-Detection` (kelas induk proyek) dibuang |
| `golongan` | MOTOR → motorcycle · MOBIL → car · BUS KECIL / BUS BESAR → bus · PICK UP, TRUK*, TRAILER → truck · MOBIL BESAR, LAINNYA → kelas dari best.onnx + **review** |
| `indonesia_vehicles` | `1_` → motorcycle · `2_`, `3_` → car · `4_pick_up_truk_kecil` → truck + **review** (tercampur blind van) · `5a`, `5b` → bus · `6a`…`7c` → truck · `8_` dibuang |

Nama kelas yang **dipakai di label tetapi tidak ada di tabel** menghentikan tool sebelum menulis apa pun.
Tool tidak menebak. Tambahkan aturan sendiri dengan `--map`:

```bat
--map "excavator=drop,minibus=bus?"
```

Target `--map`:
- `motorcycle` / `car` / `bus` / `truck`;
- `<kelas>?`: dipetakan dan wajib direview;
- `?`: kelasnya diambil dari deteksi best.onnx dan wajib direview. Bila best.onnx tidak mendeteksi apa pun di
  kotak itu, seluruh gambar dilewati;
- `drop`: kotak dibuang.

### Mengunduh (Anda sendiri, dengan akun Anda sendiri)

**Roboflow** (empat sumber CC BY 4.0):
1. Buka URL dataset dan login dengan akun Roboflow Anda.
2. Klik **Fork Dataset** untuk menyalin dataset ke workspace Anda.
3. Di workspace Anda, buat **versi baru** (*Generate*):
   - Preprocessing: **hapus Resize**. Auto-Orient boleh tetap.
   - Augmentation: **tidak ada**.
   - Pembagian train/valid/test bebas, karena semuanya masuk split train kita.

   Versi milik pemilik dataset biasanya sudah di-resize 640 dan diaugmentasi. Tool hanya mengambil satu
   salinan `.rf.` per gambar asli dan memberi PERINGATAN bila menemukan augmentasi.
4. **Export Dataset** → format **YOLOv11** → *Download zip to computer*.
5. Ekstrak ke folder baru yang kosong **di luar** `finetune_data`, mis. `C:\data_publik\pickup_overload\`
   (berisi `data.yaml`, `train\`, `valid\`, `test\`).

**Thai TR1:**
1. Unduh zip lewat link Google Drive di README repo GitHub di atas.
2. Ekstrak ke `C:\data_publik\thai_tr1\`.
3. Folder ini tidak punya `data.yaml`, jadi urutan kelas diberikan lewat `--classes`. README repo menulis
   urutan *car, bus, taxi, bike, pickup, truck, trailer* tanpa menyebut id. Setelah impor, buka beberapa
   gambar di `review\preview_external\` untuk memastikan kelasnya benar. Urutan yang salah membuat semua
   label salah.

### Aturan wajib

1. **Lengkapi label kendaraan lain.** Tool menambahkan deteksi best.onnx yang belum punya kotak. Tetapi
   best.onnx justru gagal pada kendaraan seperti pickup tampak belakang, jadi kendaraan yang terlewat model
   harus digambar manual. **Setiap** gambar `ext_*` dilihat sekali di labelImg, tanpa pengecualian.
2. **Cek konvensi pickup double-cab di FD_FOCUS dulu.** Buka beberapa gambar FD_FOCUS train berisi pickup
   kabin ganda (Hilux, Triton, Navara double cabin) dan lihat kelasnya. Tool memetakan semua pickup ke
   truck (konvensi bagian 2). Bila FD_FOCUS memberi kelas car pada double-cab, ubah kotak double-cab di
   gambar `ext_*` menjadi car. Gambar dengan alasan review *"dilihat best.onnx sebagai kelas lain"* paling
   mungkin berisi kasus ini.
3. **200–500 gambar dari semua sumber publik.** Lebih dari itu, data publik mendominasi frame input1/input3
   dan replay FD_FOCUS. Atur dengan `--max` per sumber.
4. **Hanya split train.** Tool menolak `--split val` / `test`. Val dan test tetap frame input1–4, jadi
   kriteria A–D tidak berubah dan tetap sebanding.
5. **Jangan tampilkan gambar pihak ketiga di naskah** (gambar, crop, atau preview). Untuk ilustrasi, pakai
   frame video Anda sendiri. Di naskah cukup tulis sumber, lisensi, sitasi, dan jumlah gambar per tahap filter.
6. CC BY 4.0 mewajibkan atribusi dan pernyataan perubahan. Tulis bahwa label dipetakan ke empat kelas dan
   dilengkapi.

### Perintah

Selalu `--dry-run` dulu: hasil peta kelas, jumlah yang tersaring per filter, dan perkiraan waktu.

```bat
python tools\import_external_dataset.py --list-presets
python tools\import_external_dataset.py C:\data_publik\thai_tr1 --preset thai_tr1 --classes "car,bus,taxi,bike,pickup,truck,trailer" --only-with pickup --max 200 --dry-run
python tools\import_external_dataset.py C:\data_publik\thai_tr1 --preset thai_tr1 --classes "car,bus,taxi,bike,pickup,truck,trailer" --only-with pickup --max 200
python tools\import_external_dataset.py C:\data_publik\pickup_overload --preset pickup_overload --max 150
python tools\import_external_dataset.py C:\data_publik\golongan --preset golongan --only-with "pick up" --max 100
python tools\prepare_finetune_dataset.py check
python tools\prepare_finetune_dataset.py pack
```

Dataset lain tanpa preset: `--source-name <nama> --map "..." --url ... --license ... --citation ...`.

### Yang dilakukan tool

**Filter** (setiap file yang dilewati tercatat di `review\external_filter_<sumber>.csv` beserta alasannya):

| Filter | Aturan |
|---|---|
| Pola nama preset | `thai_tr1`: hanya `camXX_*`. |
| Foto stok / sintetis | Nama berisi `istockphoto`, `gettyimages`, `260nw`, `depositphotos`, `stock-photo-`, `empty_truk_`, `shutterstock`, `dreamstime`, `alamy`, `123rf`, `adobestock`. Tambahan: `--skip-pattern`. |
| Salinan augmentasi Roboflow | Dikelompokkan per nama sebelum `.rf.`, diambil satu (salinan dari valid/test diutamakan karena tidak pernah diaugmentasi). |
| Label | Tanpa label, label rusak, atau tanpa kotak kendaraan setelah peta kelas: dilewati. Baris poligon diubah menjadi kotak pembungkusnya. |
| `--only-with` | Hanya gambar yang berisi kelas **sumber** ini, mis. `--only-with pickup`. |
| Ukuran | Sisi terpanjang < 500 px dilewati (`--min-side`). Yang > 1920 px diperkecil (`--max-side`). |
| Orientasi EXIF | Gambar dengan tag rotasi dilewati, karena kotaknya bisa tidak cocok dengan piksel. |
| Mirip `finetune_data` | dHash 8×8 (sama dengan sel 4 notebook), Hamming ≤ 6, terhadap gambar **semua split** (termasuk impor sumber lain). |
| Mirip di dalam sumber | dHash yang sama. Untuk kamera statis (Thai TR1), `--dedupe-with-labels` hanya membuang frame yang kotaknya juga sama, sehingga frame dengan kendaraan berbeda tetap dipakai. |
| `--max N` | Total gambar dari sumber ini. Kuota per kamera (`camXX`) atau prefiks nama sebanding ukurannya (minimal 1), diambil berjarak sepanjang urutan nama. |

**Melengkapi label** dengan best.onnx, setelan pre-label `extract`: imgsz 1280, conf 0,25, iou 0,5.
Setelan aplikasi tetap 960.
- Deteksi yang IoU-nya < 0,3 terhadap **semua** kotak yang ada ditambahkan ke label. Di preview kotak ini
  digambar oranye putus-putus.
- Deteksi kelas ganda di satu kendaraan dibuang dulu; yang conf-nya tertinggi tetap (sama dengan `extract`).
- Kotak asli ganda sekelas (IoU > 0,9) dibuang satu.
- Kotak ganda (IoU ≥ 0,70) dan kotak bersarang (≥ 85 % di dalam kotak lain) ditandai. Ini kasus yang juga
  diperingatkan `check`.
- Kelas review (bike, `4_`, MOBIL BESAR, LAINNYA) dicatat bersama pendapat best.onnx tentang kotak itu.

**Hasil:**

| Path | Isi |
|---|---|
| `images\train\ext_<sumber>_*.jpg` | JPEG apa adanya. PNG/WebP/BMP dikonversi (kualitas 95). |
| `labels\train\ext_<sumber>_*.txt` | Label YOLO 4 kelas. |
| `review\external_review.csv` | Satu baris per gambar: prioritas, sumber, file asli + sha1, jumlah kotak asli/ditambah/dibuang, kelas, alasan review. Urut prioritas. |
| `review\external_sources.csv` | Sumber, URL, lisensi, sitasi, folder asal, perintah, jumlah gambar. |
| `review\external_filter_<sumber>.csv` | Keputusan untuk setiap file sumber. |
| `review\preview_external\*.jpg` | Kotak sumber (tebal), tambahan best.onnx (oranye putus-putus), yang wajib diperiksa (kuning), yang dibuang (abu-abu). |

**Prioritas review:**
- **P1**: kelas review, kelas dari best.onnx, kotak ganda/bersarang, kotak sangat kecil.
- **P2**: kotak tambahan best.onnx (hapus yang salah, rapatkan yang longgar), atau kotak sumber yang dilihat
  best.onnx sebagai kelas lain.
- **P3**: tanpa tanda khusus. Tetap dilihat sekali untuk melengkapi kendaraan yang terlewat.

Review dengan labelImg pada `images\train` seperti langkah 2, lalu jalankan `check`. Gambar `ext_*` diringkas
menjadi satu PERINGATAN *"N gambar ext_* dari dataset publik ... normal"*. `pack` ikut menyertakan
`review\external_*.csv` (sumber, lisensi, kotak per gambar) di zip sebagai jejak asal data.

**Waktu di mini PC i5-2400S** (uji 16-10-2026, gambar 720–1280 px):
- 2,1–2,7 s/gambar, gambar pertama ±7 s;
- 200 gambar ±10 menit;
- menyaring gambar sumber (baca + dHash) ±9 ms/gambar bila file sudah di cache disk, jadi ±10–30 s per
  1000 gambar; pembacaan pertama dari disk bisa lebih lama.

**Bisa dilanjutkan.** Bila terputus, jalankan perintah yang sama lagi. Gambar yang sudah diimpor dikenali dari
sha1 file aslinya di `external_review.csv` lalu dilewati. `--max` menghitung gambar yang sudah ada,
termasuk yang kemudian Anda hapus saat review, sehingga gambar itu tidak diimpor lagi.

**Mengulang satu sumber dari nol:** tool tidak menghapus apa pun. Hapus sendiri:
- `images\train\ext_<sumber>_*`;
- `labels\train\ext_<sumber>_*`;
- `review\preview_external\ext_<sumber>_*`;
- baris sumber itu di `review\external_review.csv`.

### Dampak pada notebook

- **Sel 4** (dHash FD_FOCUS vs data baru) kini juga memeriksa gambar `ext_*`. Hit pada gambar `ext_*` berarti
  gambar publik itu sudah ada di FD_FOCUS. Itu bukan kebocoran ke test, tetapi gambar ganda di train: catat,
  dan sebaiknya hapus gambar `ext_*` itu.
- **Sel 5** menghitung k (pengulangan) dari frame input1/input3 **saja**. Gambar publik `ext_*` disalin **sekali**
  ke `ext_train` (diubah 17-10-2026; sebelumnya gambar publik ikut menurunkan k). Dengan replay 3000 gambar FD_FOCUS
  dan 100 frame input, k tetap 3.
- **Sel 3** juga mengekstrak `finetune_ext_test.zip` bila ada, dan **sel 4** ikut mencari kemiripannya dengan
  FD_FOCUS. **Sel 8b** menghitung kriteria E. Cadangan notebook sebelum perubahan: `tools\finetune_colab.ipynb.bak-20261017`.
- Kriteria A–D tidak berubah: val dan test tetap frame input1–4.

### Uji eksternal tampak depan & belakang (kriteria E)

Frame test input2/input4 hanya berisi sedikit pickup (L300 dan pickup putih tampak depan di input4). Untuk mengukur
"pickup/truk terdeteksi dari depan **dan** belakang", sebagian kamera dataset publik dijadikan **uji eksternal**:
tidak pernah dilatih, label sumber tanpa bantuan model, pandangan setiap kotak truck dicatat di `views.csv`.

```bat
python tools\import_external_dataset.py C:\data_publik\thai_tr1 --preset thai_tr1 --classes "car,bus,taxi,bike,pickup,truck,trailer" --dry-run --list-groups
python tools\import_external_dataset.py C:\data_publik\thai_tr1 --preset thai_tr1 --classes "car,bus,taxi,bike,pickup,truck,trailer" --holdout --groups cam05 cam12 --only-with pickup truck --max 150
python tools\import_external_dataset.py C:\data_publik\thai_tr1 --preset thai_tr1 --classes "car,bus,taxi,bike,pickup,truck,trailer" --exclude-groups cam05 cam12 --only-with pickup --max 250
python tools\eval_external.py views
python tools\eval_external.py check
python tools\eval_external.py pack
python tools\eval_external.py eval --old best.onnx --new best_ft1.onnx
```

- Kamera di `--groups` (uji) dan `--exclude-groups` (train) harus **sama**. dHash dicek silang antara
  `finetune_data` dan `finetune_ext_test`.
- `views` membuat crop setiap kotak truck di `finetune_ext_test\review\crops\` dan baris `views.csv`; isi kolom
  `pandangan` dengan `depan`, `belakang`, `samping`, atau `tidak_jelas`.
- `pack` membuat `finetune_ext_test.zip`. Unggah ke `MyDrive/FT_PARKIR/` agar sel 8b ikut menilai.
- Thai TR1 hanya melabel kendaraan yang cukup besar/dekat. Karena itu impor **train** memotong bagian atas gambar
  sampai kotak sumber teratas (`--crop-to-labels`, preset 12 px) dan menutup kendaraan kecil (< 32 px) yang hanya
  ditemukan best.onnx (`--mask-small`). **Uji eksternal** tetap gambar utuh; `eval` dan sel 8b mengabaikan prediksi
  yang seluruhnya di atas kotak label teratas (`--full-image` untuk mematikan).
- `eval` menjalankan kedua model dengan setelan aplikasi (±2,3 s/gambar di mini PC). Hasilnya ditulis ke
  `finetune_ext_test\eval\<lama>_vs_<baru>\` (`ringkasan.txt`, `per_kotak.csv`, gambar berdampingan).

### Teks usulan untuk tesis

> Untuk menambah variasi pickup tampak belakang di luar video penelitian, data latih ditambah N gambar dari
> dataset publik [sitasi per sumber]. Label sumber dipetakan berdasarkan nama kelas ke empat kelas model
> (pickup = truck); kelas yang meragukan diperiksa manual. Kendaraan lain yang tidak berlabel di dataset sumber
> dilengkapi semi-otomatis: deteksi best.pt ditambahkan sebagai kandidat, lalu setiap gambar diperiksa
> manual. Gambar stok/sintetis, salinan augmentasi, gambar dengan sisi terpanjang < 500 piksel, dan gambar
> yang mirip (dHash, jarak Hamming ≤ 6) dengan gambar lain atau dengan frame video penelitian dibuang. Data
> publik hanya dipakai pada split latih; validasi dan uji tetap frame video penelitian.

Jumlah per tahap filter diambil dari ringkasan tool dan `external_filter_<sumber>.csv`.
