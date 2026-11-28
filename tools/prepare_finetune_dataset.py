"""
tools/prepare_finetune_dataset.py
─────────────────────────────────────────────────────────────────
Menyiapkan dataset fine-tune best.pt (YOLO11m, 4 kelas: 0 motorcycle, 1 car,
2 bus, 3 truck) dari video input1-4, untuk dilatih di Google Colab dengan
tools/finetune_colab.ipynb. Prosedur lengkap: tools/README_finetune.md.

Perintah:
  extract  ambil frame sesuai rencana (split train / val / test), pre-label
           dengan best.onnx / best.pt SENDIRI (tidak ada model lain yang dipakai
           atau diunduh), tambah kotak manual pickup hijau input3 (truck) dan
           buggy oranye input1 (car), lalu tulis label YOLO + bahan review.
  check    periksa label SETELAH review manusia (format, kelas, kebocoran,
           kotak ganda / bersarang, kelas kendaraan diam konsisten).
  pack     check, lalu kemas menjadi <out>.zip untuk diunggah ke Google Drive.
  compare  bandingkan dua model (mis. best.onnx vs best_ft1.onnx) pada frame
           val / test dengan SETELAN APLIKASI (imgsz 960, conf 0,25, iou 0,5).

Split bawaan (DEFAULT_PLAN; cetak dengan `extract --dump-plan`):
  train : input1 & input3 detik 1-148 (tiap 3 s)            100 frame
  jeda  : detik 151-179 tidak diambil sama sekali (>= 30 s)
  val   : input1 & input3 detik 180-325 (tiap 5 s)           60 frame
  test  : input4 detik 1-326 (tiap 5 s) + input2 detik 1-18   84 frame
          (held-out: TIDAK pernah dipakai latih / memilih model; dilabel dari nol)

Cara kerja extract (hemat RAM, bisa dilanjutkan, tulis atomik):
  Tahap 1 per frame: decode -> tulis gambar -> inferensi -> tulis _cache/<frame>.json.
          Hanya SATU frame di memori. Setiap file ditulis ke file sementara lalu
          di-rename (os.replace), jadi run yang terputus tidak meninggalkan file
          setengah jadi. Frame yang gambar + cache-nya sudah ada DILEWATI.
  Tahap 2 untuk SEMUA frame di cache: buang duplikat lintas kelas, buang potongan
          bersarang, kotak manual, seragamkan kelas kendaraan diam, kandidat,
          antrean review, preview, CSV. Murah (tanpa model) dan diulang tiap run.
  Label yang SUDAH DIUBAH manusia tidak pernah ditimpa (dibandingkan dengan sha1
  pre-label di review/prelabel_sha1.csv); --force menyalinnya ke backup/ dulu.
  Tidak ada kotak model yang dibuang diam-diam: setiap kotak yang dibuang
  (duplikat, potongan, diganti kotak manual) tercatat di review/dihapus.csv,
  digambar abu-abu di preview, dan masuk antrean review.

Folder hasil (default <root project>/finetune_data):
  data.yaml  classes.txt  manifest.csv  manual_boxes.csv  plan_used.json
  images/{train,val,test}/<video>_tNNN.jpg
  labels/{train,val,test}/<video>_tNNN.txt   (+ classes.txt untuk labelImg)
  review/PANDUAN_REVIEW.txt  ANTREAN_REVIEW.txt  review_queue.csv  candidates.csv
  review/dihapus.csv  prelabel_raw.jsonl  prelabel_sha1.csv  check_report.txt
  review/preview/{train,val,test}/<video>_tNNN.jpg
  _cache/<video>_tNNN.json     (deteksi mentah per frame; dasar run berikutnya)
  backup/<waktu>/...           (label lama yang tertimpa oleh --force)
  compare/<lama>_vs_<baru>/    (hasil perintah compare)

Contoh (dari root project, di environment aplikasi):
  python tools\\prepare_finetune_dataset.py extract --dry-run
  python tools\\prepare_finetune_dataset.py extract
  python tools\\prepare_finetune_dataset.py check
  python tools\\prepare_finetune_dataset.py pack
  python tools\\prepare_finetune_dataset.py compare --old best.onnx --new best_ft1.onnx
Uji kecil dulu (2 frame per segmen, folder terpisah):
  python tools\\prepare_finetune_dataset.py extract --limit 2 --out C:\\temp\\ft_uji
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Tanpa cek internet / auto-install oleh Ultralytics: TIDAK ADA model yang diunduh
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════
# KONFIGURASI
# ══════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent.parent      # root project (induk folder tools/)

CLASSES    = ["motorcycle", "car", "bus", "truck"]  # urutan = id kelas best.pt, JANGAN diubah
CLS_ID     = {name: i for i, name in enumerate(CLASSES)}
FOUR_WHEEL = {1, 2, 3}                              # car / bus / truck
SPLITS     = ("train", "val", "test")

PRELABEL_CONF        = 0.25   # = VEHICLE_CONF backend: kotak >= ini ditulis ke file label
CANDIDATE_CONF       = 0.10   # 0,10-0,25: hanya dicatat sebagai kandidat untuk reviewer
NMS_IOU              = 0.50   # = IOU backend (NMS per kelas, sama seperti aplikasi)
DUP_IOU              = 0.80   # dua kotak BEDA kelas dengan IoU >= ini = satu kendaraan berkelas ganda.
                              # Semua pasangan kelas ganda di input1-4 ber-IoU 0,88-1,00 (Innova, L300,
                              # SUV input1); 0,80 tidak menggabungkan mobil lewat di depan truk diam.
NEST_IOM             = 0.85   # kotak car/bus/truck yang >= 85 % luasnya di dalam kotak lain (IoU < DUP_IOU):
                              # POTONGAN kendaraan yang sama (sedan input1 t001: car 0,31 di dalam car 0,74,
                              # IoU 0,45 -> lolos NMS) ATAU kendaraan lain di belakangnya.
NEST_EDGE_TOL_PX     = 5      # potongan = kotak kecil yang >= NEST_FRAGMENT_EDGES sisinya berimpit
NEST_EDGE_TOL_FRAC   = 0.06   #   (selisih <= max(5 px, 6 % sisi pendek kotak besar)) dengan kotak besar
NEST_FRAGMENT_EDGES  = 2      #   dan conf-nya lebih rendah -> dibuang + antrean prioritas 1 (sedan input1
                              #   t001: kiri 0 / atas 2 px; t073: kanan 4,9 / bawah 2,3 px). Selain itu
                              #   (mobil di balik SUV / buggy: paling banyak 1 sisi) TIDAK dibuang, hanya
                              #   ditandai BERSARANG?.
CATATAN_SPESIFIK_S   = 60     # catatan rencana yang berlaku <= sekian detik = kejadian spesifik -> P1, lebih lama -> P2
CANDIDATE_MAX_IOU    = 0.30   # kandidat yang menumpuk kotak berlabel: potongan ATAU kendaraan lewat -> antrean
MANUAL_OVERRIDE_IOU  = 0.45   # kotak model di atas kendaraan manual diganti kotak manual, HANYA bila
                              # kendaraan manual tidak tertutup (status ok)
OVERRIDE_SAME_IOU    = 0.70   # kotak yang diganti dengan IoU < ini (atau motor) = mungkin kendaraan lain -> P1
HARMONIZE_IOU        = 0.70   # kotak di posisi yang sama antar-frame = kendaraan diam yang sama
HARMONIZE_MIN_FRAMES = 3      # kelas diseragamkan hanya untuk kendaraan diam >= sekian frame
VOTE_MARGIN          = 2.0    # suara kelas pemenang < 2x runner-up -> prioritas 1 (reviewer memutuskan)
CAND_STATIC_IOU      = 0.50   # kandidat 0,10-0,25 di tempat yang sama dengan kotak (label/kandidat) ...
CAND_STATIC_FRAMES   = 3      # ... di >= sekian frame lain video itu = kendaraan diam nyata -> prioritas 1

SEARCH_PX       = 24     # jangkauan geser kotak manual (piksel, tiap sisi)
MATCH_OK        = 0.60   # skor template minimum; di bawahnya frame ditandai cek_oklusi
LEAK_MIN_GAP    = 30     # detik minimum antara segmen beda split dari video yang sama
JPEG_QUALITY    = 95     # gambar latih
PREVIEW_QUALITY = 85
GRAB_MAX_SKIP   = 60     # lompatan frame <= ini pakai grab() berurutan, lebih dari itu seek (sama dengan backend)

CHECK_DUP_IOU        = 0.70  # check: dua kotak dengan IoU >= ini di satu gambar = kemungkinan ganda
CHECK_MIN_PX         = 4     # check: kotak lebih kecil dari ini (lebar / tinggi) dicurigai salah klik
CHECK_CLS_MIN_FRAMES = 3     # check: kendaraan diam di >= sekian frame dengan kelas berbeda-beda = peringatan

# compare: SAMA dengan setelan aplikasi (backend VEHICLE_IMGSZ / VEHICLE_CONF / IOU). Jangan diubah.
APP_IMGSZ, APP_CONF, APP_IOU = 960, 0.25, 0.50
EVAL_MATCH_IOU = 0.50

# Perkiraan waktu di mini PC i5-2400S (diukur 15-10-2026 pada uji --limit 3: best.onnx imgsz 1280
# 3,3 s/frame stabil, frame pertama ~8 s; decode + tulis 0,21-0,25 s; tahap 2 ~0,1 s/frame)
EST_INFER_S  = {".onnx": 3.3, ".pt": 5.5}   # detik per frame pre-label di imgsz 1280 (naik ~kuadrat imgsz)
EST_DECODE_S = 0.25                          # decode + tulis gambar per frame
EST_STAGE2_S = 0.10                          # tahap 2 (preview, label) per frame
EST_FIXED_S  = 20                            # muat model + pemanasan + frame acuan template
EST_APP_S    = {".onnx": 1.15, ".pt": 1.9}   # compare: detik per frame per model di imgsz 960

DEFAULT_PLAN = {
    "keterangan": "Rencana bawaan fine-tune: pickup hijau input3 + buggy oranye input1. "
                  "input2 & input4 = holdout (hanya test). Waktu dalam detik video (bilangan bulat).",
    "holdout_videos": ["input2.mp4", "input4.mp4"],
    "segments": [
        {"video": "input1.mp4", "split": "train", "start": 1,   "end": 150, "step": 3},
        {"video": "input1.mp4", "split": "val",   "start": 180, "end": 329, "step": 5},
        {"video": "input3.mp4", "split": "train", "start": 1,   "end": 150, "step": 3},
        {"video": "input3.mp4", "split": "val",   "start": 180, "end": 329, "step": 5},
        {"video": "input4.mp4", "split": "test",  "start": 1,   "end": 330, "step": 5},
        {"video": "input2.mp4", "split": "test",  "start": 1,   "end": 18,  "step": 1},
    ],
    # Kotak xyxy di piksel video asli (1280x720), diukur pada crop bergrid. Kendaraan diam:
    # kotak digeser per frame dengan template matching (kamera nyaris statis, geser 0-3 px).
    "manual_vehicles": [
        {"id": "pickup_hijau", "video": "input3.mp4", "cls": "truck",
         "start": 0, "end": 331, "box": [819, 332, 1016, 530], "ref_t": 1},
        {"id": "buggy_oranye", "video": "input1.mp4", "cls": "car",
         "start": 0, "end": 225, "box": [857, 401, 1062, 509], "ref_t": 221},
    ],
    "notes": [
        {"video": "input1.mp4", "start": 226, "end": 245,
         "text": "Buggy oranye mulai bergerak / pergi: gambar kotak car manual selama masih terlihat."},
        {"video": "input1.mp4", "start": 0, "end": 225,
         "text": "Orang berdiri di depan buggy: kotak buggy tetap menutup seluruh bodi yang terlihat (tanpa tiang bendera kuning)."},
        {"video": "input3.mp4", "start": 275, "end": 290,
         "text": "Skuter besar di latar depan (x~418-542, sekitar 281 s) tidak terdeteksi model: tambahkan motorcycle bila ada."},
        {"video": "input4.mp4", "start": 76, "end": 84,
         "text": "MPV putih lewat menutup L300 hijau: dua kotak terpisah, L300 hanya bagian yang terlihat."},
        {"video": "input2.mp4", "start": 16, "end": 18,
         "text": "Brio putih lewat di depan sedan abu: dua kotak terpisah bila keduanya terlihat."},
    ],
}

# Warna preview (BGR)
CLS_COLOR  = {0: (255, 150, 0), 1: (0, 200, 0), 2: (255, 255, 0), 3: (0, 0, 255)}   # biru, hijau, cyan, merah
CAND_COLOR = (0, 140, 255)      # oranye
GONE_COLOR = (170, 170, 170)    # abu-abu: dibuang otomatis
MANUAL_TXT = (255, 0, 255)      # magenta
NEST_COLOR = (0, 255, 255)      # kuning
HEADER_H   = 46

# Antrean review: alasan -> (prioritas, tindakan untuk reviewer)
ACTIONS = {
    "label_dari_nol":          (1, "Split test: gambar SEMUA kendaraan dari nol, tanpa melihat deteksi model mana pun."),
    "catatan":                 (1, "Ikuti catatan di kolom detail."),
    "pre_label_kosong":        (1, "Model tidak menemukan kendaraan: gambar semua kendaraan yang terlihat."),
    "manual_cek_oklusi":       (1, "Kotak manual mungkin tertutup orang/kendaraan: >50 % tertutup -> perkecil ke bagian "
                                   "yang terlihat; terlihat < ~20 % -> hapus kotaknya. Kendaraan yang menutupi diberi kotak sendiri."),
    "potongan_dihapus":        (1, "Kotak kecil abu-abu DIHAPUS otomatis karena tampak potongan kendaraan yang sama. Bila "
                                   "sebenarnya kendaraan LAIN (di belakang / lewat), gambar ulang kotaknya."),
    "kotak_bersarang":         (1, "Tanda BERSARANG?: potongan kendaraan yang sama -> hapus kotak kecil; kendaraan lain "
                                   "di belakang -> biarkan dan rapatkan ke bagian yang terlihat."),
    "kandidat_diam":           (1, "Kotak oranye tebal '?! DIAM' hampir pasti kendaraan diam nyata yang conf-nya rendah: "
                                   "TAMBAHKAN kotaknya (kelas sesuai tabel konvensi)."),
    "kelas_diseragamkan_RAGU": (1, "Kelas kendaraan diam diseragamkan, tetapi suaranya hampir seri: tentukan kelas yang "
                                   "benar dari tabel konvensi dan pakai kelas itu di SEMUA frame (train dan val)."),
    "diganti_manual_beda":     (1, "Kotak model di posisi pickup/buggy dibuang padahal bentuknya berbeda: bila itu "
                                   "kendaraan LAIN yang lewat / di belakang, gambar kotaknya."),
    "kelas_diseragamkan":      (2, "Kelas kendaraan diam diseragamkan: pastikan sesuai tabel konvensi."),
    "catatan_umum":            (2, "Catatan umum yang berlaku untuk banyak frame: ikuti kolom detail."),
    "diganti_manual":          (2, "Kotak model kendaraan manual diganti kotak manual (normal): lihat sekilas, pastikan "
                                   "bukan kendaraan lain."),
    "duplikat_kelas":          (2, "Kotak kelas lain di kendaraan yang sama dibuang (normal): pastikan kelas yang tersisa benar."),
    "kandidat_tumpang_lewat":  (2, "Kotak oranye putus-putus menumpuk kotak berlabel dan hanya muncul di frame ini: "
                                   "kendaraan LAIN yang lewat -> tambahkan; bagian kendaraan yang sama -> abaikan."),
    "kandidat_lemah":          (2, "Kotak oranye tipis (conf 0,10-0,25, TIDAK di label): kendaraan nyata -> tambahkan; "
                                   "bukan kendaraan -> abaikan."),
    "duplikat_kelas_lemah":    (3, "Info: duplikat kelas di antara kotak lemah (tidak di label)."),
    "kandidat_tumpang_diam":   (3, "Info: kotak lemah yang selalu menumpuk kendaraan diam (biasanya potongan). Abaikan "
                                   "kecuali jelas kendaraan lain."),
}


def _safe_stdout() -> None:
    """Keluaran dialihkan ke file / pipe di Windows: cp1252 tidak mengenal ─ ≈ dsb."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _resolve(raw: str) -> Path:
    """Path relatif yang tidak ada di folder kerja dicoba lagi terhadap root project."""
    path = Path(raw)
    if not path.is_absolute() and not path.exists() and (ROOT / path).exists():
        return ROOT / path
    return path


# ══════════════════════════════════════════════════════════════
# HELPER: geometri, file atomik, CSV, format YOLO
# ══════════════════════════════════════════════════════════════

def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iom(a, b) -> float:
    """Luas irisan dibagi luas kotak yang LEBIH KECIL (1,0 = satu kotak seluruhnya di dalam yang lain)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min(area(a), area(b))
    return ix * iy / small if small > 0 else 0.0


def clip_box(box, W: int, H: int) -> List[int]:
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    return [max(0, min(W, x1)), max(0, min(H, y1)), max(0, min(W, x2)), max(0, min(H, y2))]


def box_txt(box) -> str:
    return "[" + ",".join(str(int(round(v))) for v in box) + "]"


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes, durable: bool = True) -> None:
    """Tulis ke file sementara di folder yang sama, lalu os.replace: file tujuan selalu utuh."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        if durable:
            f.flush()
            os.fsync(f.fileno())
    for attempt in range(10):                 # antivirus / pengindeks Windows kadang mengunci sesaat
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8", durable: bool = True) -> None:
    _atomic_write_bytes(path, text.encode(encoding), durable)


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:          # -sig: CSV yang disimpan Excel
        return list(csv.DictReader(f))


def write_csv(path: Path, fields: List[str], rows: List[dict], excel: bool = False) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    _atomic_write_text(path, buf.getvalue(), "utf-8-sig" if excel else "utf-8")


def merge_csv(path: Path, fields: List[str], new_rows: List[dict], replaced: set) -> None:
    """Baris lama untuk gambar di `replaced` diganti; baris gambar lain dipertahankan."""
    rows = [r for r in read_csv(path) if r.get("image") not in replaced] + new_rows
    rows.sort(key=lambda r: (r.get("split", ""), r.get("image", "")))
    write_csv(path, fields, rows)


def yolo_line(cls: int, box, W: int, H: int) -> Optional[str]:
    x1, y1, x2, y2 = clip_box(box, W, H)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")


def parse_label(path: Path, W: int, H: int):
    """Return (list (cls, [x1,y1,x2,y2] piksel), list pesan error)."""
    boxes, errors = [], []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"baris {n}: {len(parts)} kolom (harus 5; label poligon/segmen tidak dipakai)")
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"baris {n}: bukan angka: {line.strip()!r}")
            continue
        if not 0 <= cls < len(CLASSES):
            errors.append(f"baris {n}: kelas {cls} di luar 0-{len(CLASSES) - 1}")
            continue
        if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
            errors.append(f"baris {n}: koordinat tidak ternormalisasi: {line.strip()!r}")
            continue
        if x - w / 2 < -0.002 or x + w / 2 > 1.002 or y - h / 2 < -0.002 or y + h / 2 > 1.002:
            errors.append(f"baris {n}: kotak keluar dari gambar")
            continue
        boxes.append((cls, [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
    return boxes, errors


# ══════════════════════════════════════════════════════════════
# RENCANA & VIDEO
# ══════════════════════════════════════════════════════════════

def load_plan(path: Optional[str]) -> dict:
    if path:
        plan = json.loads(Path(path).read_text(encoding="utf-8-sig"))   # -sig: JSON dari Notepad ber-BOM
    else:
        plan = json.loads(json.dumps(DEFAULT_PLAN))      # salinan, bukan objek global
    bad = []
    for seg in plan.get("segments", []):
        if seg.get("split") not in SPLITS:
            bad.append(f"segmen {seg}: split harus salah satu dari {SPLITS}")
        for k in ("start", "end", "step"):
            if not isinstance(seg.get(k), int) or seg[k] < 0:
                bad.append(f"segmen {seg}: {k} harus bilangan bulat >= 0 (detik)")
        if isinstance(seg.get("step"), int) and seg["step"] < 1:
            bad.append(f"segmen {seg}: step minimal 1")
        if isinstance(seg.get("start"), int) and isinstance(seg.get("end"), int) and seg["end"] < seg["start"]:
            bad.append(f"segmen {seg}: end < start")
    for mv in plan.get("manual_vehicles", []):
        if mv.get("cls") not in CLS_ID:
            bad.append(f"kendaraan manual {mv.get('id')}: kelas {mv.get('cls')!r} bukan {CLASSES}")
        b = mv.get("box", [])
        if len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]):
            bad.append(f"kendaraan manual {mv.get('id')}: box harus [x1, y1, x2, y2] dengan x1<x2, y1<y2")
    # ── Aturan kebocoran ──
    holdout = set(plan.get("holdout_videos", []))
    segs = plan.get("segments", [])
    for seg in segs:
        if seg.get("video") in holdout and seg.get("split") != "test":
            bad.append(f"KEBOCORAN: {seg['video']} adalah video holdout, tetapi dipakai di split {seg['split']}")
    for i, a in enumerate(segs):
        for b in segs[i + 1:]:
            if a.get("video") != b.get("video") or a.get("split") == b.get("split"):
                continue
            gap = max(b["start"] - a["end"], a["start"] - b["end"])
            if gap < LEAK_MIN_GAP:
                bad.append(f"KEBOCORAN: {a['video']} {a['split']} {a['start']}-{a['end']} s dan "
                           f"{b['split']} {b['start']}-{b['end']} s berjarak {gap} s (< {LEAK_MIN_GAP} s)")
    if bad:
        raise SystemExit("[PLAN] Rencana tidak valid:\n  " + "\n  ".join(bad))
    return plan


def video_info(video: str) -> dict:
    path = _resolve(video)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"[VIDEO] Tidak bisa dibuka: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (math.isfinite(fps) and fps > 0):
        fps = 25.0                                   # sama dengan fallback backend
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"path": path, "fps": fps, "frames": n, "W": W, "H": H, "dur": n / fps}


def plan_frames(plan: dict, infos: Dict[str, dict]) -> List[dict]:
    frames, seen = [], {}
    for seg in plan["segments"]:
        if seg["video"] not in infos:
            continue
        info = infos[seg["video"]]
        for t in range(seg["start"], seg["end"] + 1, seg["step"]):
            frame = int(round(t * info["fps"]))      # sama dengan backend: tick_second * fps
            if frame >= info["frames"] - 1:
                break
            name = f"{Path(seg['video']).stem}_t{t:03d}"
            if name in seen:
                raise SystemExit(f"[PLAN] {name} ada di dua segmen ({seen[name]} dan {seg['split']})")
            seen[name] = seg["split"]
            frames.append({"name": name, "video": seg["video"], "split": seg["split"],
                           "t": t, "frame": frame})
    return frames


def limit_frames(frames: List[dict], n: int) -> List[dict]:
    """Maksimum n frame per segmen (video + split), diambil merata dari awal sampai akhir."""
    groups: Dict[Tuple[str, str], List[dict]] = {}
    for f in frames:
        groups.setdefault((f["video"], f["split"]), []).append(f)
    keep = set()
    for fs in groups.values():
        fs = sorted(fs, key=lambda f: f["t"])
        if len(fs) <= n:
            idx = range(len(fs))
        elif n == 1:
            idx = [len(fs) // 2]
        else:
            idx = sorted({round(i * (len(fs) - 1) / (n - 1)) for i in range(n)})
        keep |= {fs[i]["name"] for i in idx}
    return [f for f in frames if f["name"] in keep]


def read_frame_at(cap, index: int, pos: int):
    """Baca frame `index`; pos = nomor frame berikutnya yang akan dibaca cap. Return (frame, pos baru)."""
    skip = index - pos
    if 0 <= skip <= GRAB_MAX_SKIP:
        for _ in range(skip):
            if not cap.grab():
                return None, pos
            pos += 1
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return (frame if ok else None), index + 1


# ══════════════════════════════════════════════════════════════
# MODEL (best.pt / best.onnx sendiri)
# ══════════════════════════════════════════════════════════════

def default_model_path() -> Path:
    import importlib.util
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    return ROOT / "best.onnx" if has_ort and (ROOT / "best.onnx").exists() else ROOT / "best.pt"


def load_model(path: Path):
    if not path.exists():
        raise SystemExit(f"[MODEL] Tidak ada: {path}")
    from ultralytics import YOLO
    model = YOLO(str(path), task="detect")
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    if names != dict(enumerate(CLASSES)):
        raise SystemExit(f"[MODEL] Kelas {path.name} = {names}, harus {dict(enumerate(CLASSES))}")
    return model


def predict(model, frame, imgsz: int, conf: float, iou_thr: float, device: Optional[str] = None) -> List[dict]:
    kw = {"device": device} if device else {}
    r = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou_thr, verbose=False, **kw)[0]
    dets = []
    if r.boxes is not None and len(r.boxes):
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls  = r.boxes.cls.cpu().numpy().astype(int)
        cf   = r.boxes.conf.cpu().numpy()
        for b, c, s in zip(xyxy, cls, cf):
            dets.append({"cls": int(c), "conf": float(s), "box": [round(float(v), 2) for v in b], "src": "model"})
    return dets


# ══════════════════════════════════════════════════════════════
# LOGIKA PRE-LABEL
# ══════════════════════════════════════════════════════════════

def dedupe(dets: List[dict]):
    """
    NMS aplikasi dihitung PER KELAS, jadi satu kendaraan bisa punya kotak car DAN
    truck (Innova input2, L300 input4). Untuk label hanya satu yang boleh tinggal:
    yang conf-nya tertinggi. Kotak sekelas dengan IoU >= NMS_IOU sudah dibuang NMS,
    jadi yang dicari hanya pasangan BEDA kelas. Return (kept, [(dibuang, penggantinya), ...]).
    """
    kept, removed = [], []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        twin = next((k for k in kept if k["cls"] != d["cls"] and iou(d["box"], k["box"]) >= DUP_IOU), None)
        if twin is None:
            kept.append(d)
        else:
            removed.append((d, twin))
    return kept, removed


def find_nested(boxes: List[dict]) -> List[Tuple[dict, dict]]:
    """
    Pasangan car/bus/truck yang satu hampir seluruhnya di dalam yang lain (IoM >= NEST_IOM)
    padahal IoU-nya di bawah DUP_IOU. Bisa potongan kendaraan yang sama (sedan input1:
    car 0,31 [539,397,593,430] di dalam car 0,74 [539,399,617,445]) -- di aplikasi potongan
    seperti itu menjadi LID ganda --, bisa juga kendaraan lain di belakangnya (mobil di
    balik SUV / buggy). Return [(kecil, besar)].
    """
    pairs = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a["cls"] not in FOUR_WHEEL or b["cls"] not in FOUR_WHEEL:
                continue
            if a["src"] == "manual" and b["src"] == "manual":
                continue
            if iou(a["box"], b["box"]) < DUP_IOU and iom(a["box"], b["box"]) >= NEST_IOM:
                pairs.append((a, b) if area(a["box"]) < area(b["box"]) else (b, a))
    return pairs


def is_fragment(small: dict, big: dict) -> bool:
    """
    Potongan kendaraan yang sama: kotak model yang conf-nya lebih rendah dari kotak besarnya
    dan >= NEST_FRAGMENT_EDGES sisinya berimpit dengan sisi kotak besar (sedan input1: sisi kiri
    0 px, atas 2 px). Kendaraan lain di belakang hampir tidak pernah berimpit dua sisi (mobil
    di balik buggy: hanya sisi atas), jadi kotak itu tetap ada dan hanya ditandai.
    Kotak di dalam kendaraan manual yang TERTUTUP (cek_oklusi) tidak pernah dibuang: kotak
    itu kemungkinan besar kendaraan yang lewat di depannya.
    """
    if small["src"] != "model" or small["conf"] >= big["conf"]:
        return False
    if big["src"] == "manual" and big.get("status") != "ok":
        return False
    bw, bh = big["box"][2] - big["box"][0], big["box"][3] - big["box"][1]
    tol = max(NEST_EDGE_TOL_PX, NEST_EDGE_TOL_FRAC * min(bw, bh))
    shared = sum(abs(s - b) <= tol for s, b in zip(small["box"], big["box"]))
    return shared >= NEST_FRAGMENT_EDGES


def refine_static_box(gray, template, seed: List[int]):
    """
    Kendaraan diam + kamera statis: geser kotak awal ke posisi template paling cocok
    (TM_CCOEFF_NORMED) dalam jangkauan ±SEARCH_PX. Skor < MATCH_OK (tertutup orang /
    kendaraan lewat, atau sudah pindah) → kotak awal dipakai dan frame ditandai.
    """
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = seed
    th, tw = template.shape[:2]
    sx1, sy1 = max(0, x1 - SEARCH_PX), max(0, y1 - SEARCH_PX)
    sx2, sy2 = min(W, x2 + SEARCH_PX), min(H, y2 + SEARCH_PX)
    region = gray[sy1:sy2, sx1:sx2]
    if region.shape[0] < th or region.shape[1] < tw:
        return list(seed), 0.0
    res = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < MATCH_OK:
        return list(seed), float(score)
    dx, dy = sx1 + loc[0] - x1, sy1 + loc[1] - y1
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy], float(score)


def harmonize(records: List[dict]) -> List[Tuple[dict, dict, int, int, str, bool]]:
    """
    Kendaraan diam yang sama (IoU >= HARMONIZE_IOU dengan kotak pertamanya di
    >= HARMONIZE_MIN_FRAMES frame) diberi SATU kelas: suara terbanyak berbobot conf.
    Hanya car/bus/truck dari model; motor dan kotak manual tidak disentuh.
    Dipanggil per VIDEO (train + val digabung): kendaraan yang sama harus berkelas
    sama di kedua split. Return [(record, det, kelas_lama, jumlah_frame, suara, ragu)];
    ragu = pemenang < VOTE_MARGIN x runner-up (mis. SUV input1: car vs truck hampir seri).
    """
    clusters = []
    for ri, rec in enumerate(records):
        for d in rec["labels"]:
            if d["src"] != "model" or d["cls"] not in FOUR_WHEEL:
                continue
            best, best_v = None, HARMONIZE_IOU
            for c in clusters:
                if ri in c["frames"]:
                    continue
                v = iou(d["box"], c["ref"])
                if v >= best_v:
                    best, best_v = c, v
            if best is None:
                best = {"ref": d["box"], "members": [], "frames": set()}
                clusters.append(best)
            best["members"].append((rec, d))
            best["frames"].add(ri)
    changes = []
    for c in clusters:
        if len(c["frames"]) < HARMONIZE_MIN_FRAMES:
            continue
        votes: Dict[int, float] = {}
        for _, d in c["members"]:
            votes[d["cls"]] = votes.get(d["cls"], 0.0) + d["conf"]
        if len(votes) < 2:
            continue
        ranked = sorted(votes, key=votes.get, reverse=True)
        winner = ranked[0]
        unsure = votes[winner] < VOTE_MARGIN * votes[ranked[1]]
        tally  = ", ".join(f"{CLASSES[k]} {votes[k]:.2f}" for k in ranked)
        for rec, d in c["members"]:
            if d["cls"] != winner:
                changes.append((rec, d, d["cls"], len(c["frames"]), tally, unsure))
                d["orig_cls"], d["cls"] = d["cls"], winner
    return changes


def static_candidates(records: List[dict]) -> set:
    """
    Kandidat lemah (0,10-0,25, TIDAK masuk label) yang berada di tempat yang sama
    (IoU >= CAND_STATIC_IOU) dengan kotak label / kandidat di >= CAND_STATIC_FRAMES
    frame lain video yang sama: hampir pasti kendaraan diam yang nyata -- contoh motor
    jauh input1 (0,16-0,24) dan SUV input1 (0,17-0,22), keduanya kendaraan yang sekarang
    tercatat BENAR oleh aplikasi. Bila reviewer lupa menambahkannya, fine-tune justru
    menurunkan conf-nya. Return set (nama_frame, indeks kandidat).
    """
    flagged = set()
    by_video: Dict[str, List[dict]] = {}
    for r in records:
        by_video.setdefault(r["video"], []).append(r)
    for recs in by_video.values():
        for r in recs:
            for ci, d in enumerate(r["cands"]):
                support = sum(1 for o in recs if o is not r and
                              any(iou(d["box"], x["box"]) >= CAND_STATIC_IOU for x in o["labels"] + o["cands"]))
                if support >= CAND_STATIC_FRAMES:
                    flagged.add((r["name"], ci))
    return flagged


def analyse_frame(rec: dict, manual: List[dict]) -> None:
    """
    Dari deteksi mentah satu frame (rec["dets"]) + kotak manual: isi rec["labels"],
    rec["cands"], rec["removed"] (semua kotak yang dibuang + alasannya) dan rec["nested"].
    """
    dets = [{"cls": int(d["cls"]), "conf": float(d["conf"]), "box": [float(v) for v in d["box"]], "src": "model"}
            for d in rec["dets"]]
    kept, dup = dedupe(dets)
    removed = [{"det": d, "why": "duplikat_kelas", "partner": k} for d, k in dup]

    # Hanya kendaraan manual yang TIDAK tertutup boleh menggantikan kotak model: saat
    # cek_oklusi, kotak model yang menumpuk biasanya kendaraan lewat di depannya.
    visible = [m for m in manual if m["status"] == "ok"]
    still = []
    for d in kept:
        best_v, best_m = max(((iou(d["box"], m["box"]), m) for m in visible), key=lambda x: x[0], default=(0.0, None))
        if best_m is not None and best_v >= MANUAL_OVERRIDE_IOU:
            same = best_v >= OVERRIDE_SAME_IOU and d["cls"] in FOUR_WHEEL
            removed.append({"det": d, "why": "diganti_manual" if same else "diganti_manual_beda",
                            "partner": best_m, "iou": best_v})
        else:
            still.append(d)
    kept = still

    labels = [d for d in kept if d["conf"] >= PRELABEL_CONF]
    frag, nested = set(), []
    for small, big in find_nested(manual + labels):
        if is_fragment(small, big):
            if id(small) not in frag:
                frag.add(id(small))
                removed.append({"det": small, "why": "potongan", "partner": big})
        else:
            nested.append((small, big))
    labels = [d for d in labels if id(d) not in frag]
    nested = [(s, b) for s, b in nested if id(s) not in frag and id(b) not in frag]

    cands = []
    for d in kept:
        if d["conf"] < PRELABEL_CONF:
            d["overlap"] = max((iou(d["box"], o["box"]) for o in labels + manual), default=0.0) >= CANDIDATE_MAX_IOU
            cands.append(d)
    rec.update({"labels": labels, "cands": cands, "manual": manual, "removed": removed, "nested": nested})


# ══════════════════════════════════════════════════════════════
# PREVIEW
# ══════════════════════════════════════════════════════════════

def _text(img, text, org, color, scale=0.45, thick=1, min_y=HEADER_H + 12):
    x, y = int(max(2, org[0])), int(min(img.shape[0] - 4, max(min_y, org[1])))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _dashed_rect(img, box, color, thick=1, dash=7):
    x1, y1, x2, y2 = (int(v) for v in box)
    for (ax, ay), (bx, by) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(1, int(math.hypot(bx - ax, by - ay)))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            cv2.line(img, (ax + (bx - ax) * s // length, ay + (by - ay) * s // length),
                     (ax + (bx - ax) * e // length, ay + (by - ay) * e // length), color, thick, cv2.LINE_AA)


def draw_preview(frame, rec: dict, p1_reasons: List[str]):
    vis = frame.copy()
    if rec["prelabel"] or rec["manual"]:
        for g in rec["removed"]:
            d = g["det"]
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), GONE_COLOR, 1)
            why = {"duplikat_kelas": "dup", "potongan": "DIHAPUS potongan", "diganti_manual": "diganti manual",
                   "diganti_manual_beda": "DIGANTI MANUAL - lewat?"}[g["why"]]
            _text(vis, f"{why}: {CLASSES[d['cls']]} {d['conf']:.2f}", (x1, y2 + 13), GONE_COLOR, 0.38)
        for ci, d in enumerate(rec["cands"]):
            static = ci in rec["static_idx"]
            if d["overlap"]:
                _dashed_rect(vis, d["box"], CAND_COLOR, 1)
                tag = "~" if static else "~ lewat?"
            else:
                x1, y1, x2, y2 = map(int, d["box"])
                cv2.rectangle(vis, (x1, y1), (x2, y2), CAND_COLOR, 3 if static else 1)
                tag = "?! DIAM" if static else "?"
            _text(vis, f"{tag} {CLASSES[d['cls']]} {d['conf']:.2f}", (d["box"][0], d["box"][1] - 3), CAND_COLOR, 0.38)
        for d in rec["labels"]:
            x1, y1, x2, y2 = map(int, d["box"])
            col = CLS_COLOR[d["cls"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            mark = f" (asal {CLASSES[d['orig_cls']]})" if "orig_cls" in d else ""
            _text(vis, f"{CLASSES[d['cls']]} {d['conf']:.2f}{mark}", (x1, y1 - 4), col)
        for m in rec["manual"]:
            x1, y1, x2, y2 = map(int, m["box"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), CLS_COLOR[m["cls"]], 3)
            flag = "" if m["status"] == "ok" else "  CEK OKLUSI"
            _text(vis, f"MANUAL {CLASSES[m['cls']]} {m['id']} skor {m['score']:.2f}{flag}",
                  (x1, y1 - 6), MANUAL_TXT, 0.5)
        for small, _big in rec["nested"]:
            _text(vis, "BERSARANG?", (small["box"][0], small["box"][3] + 13), NEST_COLOR, 0.42)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], HEADER_H), (0, 0, 0), -1)
    if rec["prelabel"] or rec["manual"]:
        p1 = ("P1: " + ", ".join(p1_reasons)) if p1_reasons else "tanpa tanda prioritas 1"
        legend = ("tebal = label (hijau car, merah truck, biru motor, cyan bus) | MANUAL = kotak manual | "
                  "oranye = kandidat 0.10-0.25 TIDAK di label | abu = dibuang otomatis")
    else:
        p1 = "TEST: label dari nol - preview sengaja TANPA deteksi model"
        legend = "Gambar semua kendaraan di labelImg pada images\\test (bukan di preview ini)."
    _text(vis, f"{rec['name']}  [{rec['split']}]  t={rec['t']} s   {p1}", (8, 18), (255, 255, 255), 0.5, min_y=0)
    _text(vis, legend, (8, 38), (200, 200, 200), 0.42, min_y=0)
    return vis


# ══════════════════════════════════════════════════════════════
# PANDUAN REVIEW (ditulis ke review/PANDUAN_REVIEW.txt)
# ══════════════════════════════════════════════════════════════

GUIDE = r"""PANDUAN REVIEW LABEL - dataset fine-tune best.pt (pickup hijau + buggy oranye)
================================================================================
Folder dataset : <OUT>
Kelas (urutan WAJIB tetap, sama dengan best.pt): 0 motorcycle, 1 car, 2 bus, 3 truck

A. FILE
  images\<split>\*.jpg            gambar latih. JANGAN diubah, dipotong, atau diganti nama.
  labels\<split>\*.txt            label YOLO - INI yang Anda perbaiki.
  review\ANTREAN_REVIEW.txt       daftar frame yang wajib diperiksa + TINDAKAN-nya (Notepad).
  review\review_queue.csv         isi yang sama sebagai tabel (Excel / LibreOffice Calc).
  review\preview\<split>\*.jpg    gambar bertanda: apa yang ditulis tool ke label dan apa yang dibuang.
  review\candidates.csv           kotak lemah (conf 0,10-0,25) yang TIDAK masuk label.
  review\dihapus.csv              setiap kotak model yang dibuang otomatis + alasannya.

B. ALAT (semua gratis)
  1. Melihat preview: aplikasi Photos bawaan Windows (klik dua kali jpg; panah kanan/kiri).
     Preview hanya untuk DILIHAT. Jangan membuka folder preview di labelImg.
  2. Mengedit label: labelImg 1.8.6 (offline, langsung membaca/menulis format YOLO).
     labelImg 1.8.6 crash di Python 3.10 ke atas, dan mini PC ini hanya punya Python 3.11.
     Sekali saja: pasang Python 3.9 (installer Windows 64-bit dari python.org), lalu di cmd:
         py -3.9 -m venv C:\labelimg_env
         C:\labelimg_env\Scripts\pip install labelImg==1.8.6
     Buka per split (contoh train; ulangi dengan val lalu test):
         C:\labelimg_env\Scripts\labelImg.exe "<OUT>\images\train" "<OUT>\classes.txt" "<OUT>\labels\train"
     Di labelImg:
       - Tombol format di panel kiri harus bertuliskan "YOLO" (klik untuk mengganti).
       - Menu View > centang "Auto Save mode" (label tersimpan saat pindah gambar).
       - W = kotak baru, D = gambar berikutnya, A = sebelumnya, Del = hapus kotak terpilih,
         Ctrl+D = duplikat kotak, Ctrl+scroll = zoom. Ganti kelas: klik kanan kotak > Edit Label.
       - Pilih kelas HANYA dari daftar 4 kelas. JANGAN mengetik nama baru (mis. "pickup"):
         itu menambah kelas ke-5 ke classes.txt dan check akan menolak.
     Alternatif tanpa instal: makesense.ai di browser (gambar diproses di browser, tidak diunggah,
     tetapi halamannya butuh internet). Muat gambar satu split > Object Detection > isi 4 kelas
     PERSIS dengan urutan di atas > Actions > Import Annotations > YOLO (pilih semua .txt split itu
     dan file daftar kelas; bila diminta file bernama labels.txt, salin classes.txt dengan nama itu)
     > edit > Actions > Export Annotations > YOLO. Ekstrak .txt hasil export ke labels\<split>\
     (timpa), lalu WAJIB jalankan check.
  3. Antrean: review\ANTREAN_REVIEW.txt di Notepad.

C. URUTAN KERJA
  1. Buka 10 label FD_FOCUS (terutama motorcycle) dan tiru konvensinya (apakah pengendara
     ikut dikotak, kendaraan terpotong tepi gambar, dsb.). Pre-label best.pt mengikuti konvensi itu.
  2. Kerjakan ANTREAN_REVIEW.txt: prioritas 1 dulu, lalu 2. Untuk setiap frame: buka previewnya
     di Photos, lalu perbaiki label frame itu di labelImg sesuai baris TINDAKAN.
  3. Setelah antrean habis, lihat SEMUA frame lain sekali di labelImg (D, D, D, ...):
     setiap frame wajib dilihat, termasuk yang tanpa tanda.
  4. Dari root project:  python tools\prepare_finetune_dataset.py check
     Perbaiki semua ERROR, baca setiap PERINGATAN, ulangi sampai "[CHECK] OK".
  5. python tools\prepare_finetune_dataset.py pack   -> unggah finetune_data.zip ke
     Google Drive MyDrive/FT_PARKIR/ (lihat tools\README_finetune.md).

D. ARTI TANDA DI PREVIEW
  kotak tebal berwarna      = SUDAH di file label (hijau car, merah truck, biru motorcycle, cyan bus);
                              "(asal truck)" = kelasnya diseragamkan dari kelas asal itu.
  MANUAL ... (tebal 3 px)   = kotak manual pickup_hijau (truck) / buggy_oranye (car), sudah di label.
  "CEK OKLUSI"              = template tidak cocok (tertutup / sudah pindah): periksa kotak manual.
  oranye tipis "?"          = kandidat conf 0,10-0,25, TIDAK di label.
  oranye tebal "?! DIAM"    = kandidat yang muncul di tempat sama di >= 3 frame lain: hampir pasti
                              kendaraan diam nyata -> TAMBAHKAN.
  oranye putus-putus "~"    = kandidat lemah yang menumpuk kotak berlabel ("~ lewat?" = hanya di
                              frame ini: mungkin kendaraan lain yang lewat).
  abu-abu                   = kotak model yang DIBUANG otomatis: "dup" (kelas ganda), "DIHAPUS
                              potongan", "diganti manual", "DIGANTI MANUAL - lewat?".
  BERSARANG? (kuning)       = kotak kecil di dalam kotak lain, TIDAK dibuang: Anda yang memutuskan.

E. YANG DIPERIKSA DI SETIAP FRAME
 [ ] Setiap kendaraan 4 kelas yang bisa dikenali (kira-kira >= 10 px) punya TEPAT SATU kotak,
     termasuk motor yang lewat dan kendaraan di balik tembok/pagar. Kendaraan nyata tanpa label
     mengajari model untuk TIDAK melihatnya (itulah penyebab pickup dan buggy terlewat).
 [ ] Tidak ada dua kotak di satu kendaraan (car + truck / bus bertumpuk) dan tidak ada potongan
     kendaraan (separuh sedan) sebagai kotak sendiri: keduanya menjadi LID ganda di aplikasi.
 [ ] BERSARANG?: potongan kendaraan yang sama -> hapus kotak kecil; kendaraan LAIN di belakang
     (mobil di balik SUV / buggy) -> biarkan dan rapatkan ke bagian yang terlihat.
 [ ] "DIHAPUS potongan" / "DIGANTI MANUAL - lewat?" (abu-abu): bila ternyata kendaraan lain,
     gambar ulang kotaknya.
 [ ] "?! DIAM": tambahkan kotaknya. "?" dan "~ lewat?": tambahkan hanya bila memang kendaraan.
 [ ] Kelas sama untuk kendaraan yang sama di SEMUA frame (train DAN val) - lihat tabel F.
 [ ] Kotak rapat pada bagian kendaraan yang TERLIHAT (bukan perkiraan bagian yang tertutup),
     tepi kira-kira +-3 px, tanpa bayangan, tanpa antena / tiang bendera (buggy punya tiang
     bendera kuning: jangan ikut dikotak).
 [ ] Kotak MANUAL pas di bodi. CEK OKLUSI: >50 % tertutup -> perkecil ke bagian yang terlihat;
     terlihat < ~20 % -> hapus kotaknya. Orang/kendaraan yang menutupi diberi kotak sendiri
     bila kendaraan.
 [ ] Tidak ada kotak pada bukan kendaraan (orang, gerobak, spanduk, kios, bayangan, helm).
 [ ] Benda yang tidak bisa dipastikan kendaraan (titik putih di gerbang input3, objek hijau di
     balik pohon kanan pickup) dibiarkan tanpa label; jangan menebak.

F. KONVENSI KELAS
  car   : sedan, hatchback, SUV, MPV (Innova, Avanza/Xenia, Ertiga), van penumpang,
          buggy/UTV (buggy oranye input1 = car)
  truck : pickup bak terbuka / berkerangka (L300, Carry, Gran Max pick-up), truk boks,
          truk besar (pickup hijau input3 = truck)
  bus   : bus dan minibus - ikuti konvensi FD_FOCUS
  motorcycle : sepeda motor dan skuter (pengendara mengikuti konvensi FD_FOCUS)

G. KHUSUS TEST (input2, input4) - data uji held-out
  Dilabel dari nol TANPA pre-label, supaya kebenaran dasar tidak condong ke model lama.
  Jangan membuka hasil deteksi model (aplikasi, harness, preview val) saat melabel test.
  Test dinilai SEKALI untuk model akhir (lihat README_finetune.md).

H. TINDAKAN PER ALASAN DI ANTREAN
<ACTIONS>
I. CATATAN
  - Menjalankan extract lagi TANPA --force aman: label yang sudah Anda ubah tidak ditimpa
    (dibandingkan dengan review\prelabel_sha1.csv), antrean dan preview dibuat ulang.
  - extract --force menimpa label frame yang dipilih; label lama disalin ke backup\ dulu.
  - Perkiraan waktu review: train+val 160 frame +-1,5-2 jam; test 84 frame +-1,5-2 jam.
"""


def guide_text(out: Path) -> str:
    acts = "".join(f"  [P{p}] {k}\n        {a}\n" for k, (p, a) in sorted(ACTIONS.items(), key=lambda kv: kv[1][0]))
    return GUIDE.replace("<OUT>", str(out)).replace("<ACTIONS>", acts)


# ══════════════════════════════════════════════════════════════
# EXTRACT
# ══════════════════════════════════════════════════════════════

MANIFEST_FIELDS = ["image", "split", "video", "t_sec", "frame", "width", "height", "prelabel", "model", "imgsz",
                   "label_file", "n_label", "n_manual", "n_kandidat", "n_dibuang", "prioritas"]
MANUAL_FIELDS   = ["image", "split", "vehicle_id", "cls", "x1", "y1", "x2", "y2", "match_score", "status"]
QUEUE_FIELDS    = ["prioritas", "image", "split", "t_sec", "alasan", "detail", "tindakan"]
CAND_FIELDS     = ["image", "split", "jenis", "cls", "conf", "x1", "y1", "x2", "y2"]
GONE_FIELDS     = ["image", "split", "alasan", "cls", "conf", "x1", "y1", "x2", "y2", "pengganti"]
SHA_FIELDS      = ["image", "split", "sha1", "riwayat"]

DATA_YAML = """# Dibuat oleh tools/prepare_finetune_dataset.py: dataset BARU saja (input1-4, tanpa FD_FOCUS).
# Penggabungan dengan FD_FOCUS dilakukan di tools/finetune_colab.ipynb.
# Tanpa kunci `path`: Ultralytics memakai folder file ini sebagai root dataset.
train: images/train
val: images/val
test: images/test   # held-out (input2 + input4): hanya untuk evaluasi akhir
names:
  0: motorcycle
  1: car
  2: bus
  3: truck
"""


def _cache_path(out: Path, name: str) -> Path:
    return out / "_cache" / f"{name}.json"


def _read_cache(out: Path, name: str) -> Optional[dict]:
    p = _cache_path(out, name)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None                                   # rusak (seharusnya tidak terjadi: tulis atomik) -> ulang


def cmd_extract(args) -> int:
    if args.dump_plan:
        print(json.dumps(DEFAULT_PLAN, indent=2, ensure_ascii=False))
        return 0
    plan = load_plan(args.plan)
    out  = Path(args.out).resolve()

    videos = sorted({s["video"] for s in plan["segments"]})
    if args.videos:
        videos = [v for v in videos if v in args.videos or Path(v).stem in args.videos]
    infos  = {v: video_info(v) for v in videos}
    frames = [f for f in plan_frames(plan, infos) if f["split"] in args.splits]
    if args.limit:
        frames = limit_frames(frames, args.limit)
    prelabel_splits = set(args.prelabel_splits)

    # "Selesai" = gambar ada DAN cache deteksinya ada dengan split + status pre-label yang sama.
    todo, conflicts = [], []
    for f in frames:
        f["prelabel"] = f["split"] in prelabel_splits
        c = _read_cache(out, f["name"])
        if c is not None and c["split"] != f["split"]:
            conflicts.append(f"{f['name']}: di folder ini split {c['split']}, rencana sekarang {f['split']}")
            continue
        img_ok = (out / "images" / f["split"] / f"{f['name']}.jpg").exists()
        if args.force or c is None or not img_ok or bool(c["prelabel"]) != f["prelabel"]:
            todo.append(f)
    if conflicts:
        raise SystemExit("[PLAN] Rencana berbeda dengan isi folder (KEBOCORAN bila dilanjutkan):\n  " +
                         "\n  ".join(conflicts[:20]) + "\nPakai --out folder baru.")

    model_path = _resolve(args.model) if args.model else default_model_path()
    n_infer = sum(1 for f in todo if f["prelabel"])
    infer_s = EST_INFER_S.get(model_path.suffix.lower(), 3.4) * (args.imgsz / 1280) ** 2
    est_min = (n_infer * infer_s + len(todo) * EST_DECODE_S + len(frames) * EST_STAGE2_S
               + (EST_FIXED_S if todo else 0)) / 60

    print(f"[PLAN] {len(frames)} frame dipilih, {len(todo)} perlu diproses "
          f"({len(frames) - len(todo)} sudah selesai, dilewati{'; --force: diproses ulang' if args.force else ''}).")
    for split in SPLITS:
        for v in videos:
            n = sum(1 for f in frames if f["split"] == split and f["video"] == v)
            if n:
                pl = "pre-label" if split in prelabel_splits else "TANPA pre-label (dilabel dari nol)"
                print(f"        {split:<5} {v:<11} {n:>4} frame  {pl}")
    print(f"[PLAN] Pre-label: {n_infer} frame dengan {model_path.name} imgsz {args.imgsz} "
          f"(conf {CANDIDATE_CONF}, iou {NMS_IOU}); perkiraan mini PC i5-2400S ~{est_min:.0f} menit.")
    if args.dry_run:
        return 0

    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out / "labels" / split / "classes.txt", "\n".join(CLASSES) + "\n")
        (out / "review" / "preview" / split).mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out / "classes.txt", "\n".join(CLASSES) + "\n")
    _atomic_write_text(out / "data.yaml", DATA_YAML)
    old_plan = (out / "plan_used.json").read_text(encoding="utf-8") if (out / "plan_used.json").exists() else None
    new_plan = json.dumps(plan, indent=2, ensure_ascii=False)
    if old_plan is not None and old_plan != new_plan:
        print("[PLAN] Catatan: rencana berbeda dengan plan_used.json sebelumnya; plan_used.json diperbarui.")
    _atomic_write_text(out / "plan_used.json", new_plan)
    _atomic_write_text(out / "review" / "PANDUAN_REVIEW.txt", guide_text(out), "utf-8-sig")

    if todo:
        _extract_frames(todo, infos, model_path, args, out)
    _build_outputs(out, plan, forced={f["name"] for f in todo} if args.force else set())
    return 0


def _extract_frames(todo: List[dict], infos: Dict[str, dict], model_path: Path, args, out: Path) -> None:
    """Tahap 1: per frame decode -> gambar -> inferensi -> cache. Satu frame di memori."""
    model, model_sha = None, None
    if any(f["prelabel"] for f in todo):
        print(f"[MODEL] Memuat {model_path} ...")
        model_sha = sha256_file(model_path)[:16]
        model = load_model(model_path)
    started = time.perf_counter()
    t_dec = t_inf = 0.0
    n_inf = done = 0
    for v in sorted({f["video"] for f in todo}):
        vframes = sorted((f for f in todo if f["video"] == v), key=lambda f: f["frame"])
        cap = cv2.VideoCapture(str(infos[v]["path"]))
        pos = 0
        for f in vframes:
            t0 = time.perf_counter()
            frame, pos = read_frame_at(cap, f["frame"], pos)
            if frame is None:
                print(f"[VIDEO] {f['name']}: frame {f['frame']} tidak terbaca, dilewati (jalankan ulang nanti)")
                cap.release()
                cap, pos = cv2.VideoCapture(str(infos[v]["path"])), 0
                continue
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                print(f"[VIDEO] {f['name']}: gagal di-encode JPEG, dilewati")
                continue
            _atomic_write_bytes(out / "images" / f["split"] / f"{f['name']}.jpg", jpg.tobytes())
            H, W = frame.shape[:2]
            t1 = time.perf_counter()
            t_dec += t1 - t0
            dets = []
            if f["prelabel"]:
                dets = predict(model, frame, args.imgsz, CANDIDATE_CONF, NMS_IOU, args.device)
                t_inf += time.perf_counter() - t1
                n_inf += 1
            del frame, jpg                             # RAM: hanya satu frame sekaligus
            cache = {"name": f["name"], "split": f["split"], "video": v, "t": f["t"], "frame": f["frame"],
                     "W": W, "H": H, "prelabel": f["prelabel"],
                     "model": model_path.name if f["prelabel"] else "",
                     "model_sha256_16": model_sha if f["prelabel"] else "",
                     "imgsz": args.imgsz if f["prelabel"] else 0, "conf_min": CANDIDATE_CONF, "nms_iou": NMS_IOU,
                     "dets": [{"cls": d["cls"], "conf": round(d["conf"], 4), "box": d["box"]} for d in dets],
                     "dibuat": time.strftime("%Y-%m-%d %H:%M:%S")}
            _atomic_write_text(_cache_path(out, f["name"]), json.dumps(cache))
            done += 1
            if done % 5 == 0 or done == len(todo):
                el = time.perf_counter() - started
                print(f"[EXTRACT] {done}/{len(todo)} frame, {el / 60:.1f} menit, "
                      f"sisa ~{el / done * (len(todo) - done) / 60:.1f} menit", flush=True)
        cap.release()
    el = time.perf_counter() - started
    print(f"[WAKTU] tahap 1: {done} frame dalam {el:.0f} s | decode+tulis {t_dec / max(1, done):.2f} s/frame"
          + (f" | inferensi {t_inf / n_inf:.2f} s/frame ({n_inf} frame)" if n_inf else ""))


def _load_templates(plan: dict, videos_needed: set) -> Tuple[List[dict], Dict[str, np.ndarray]]:
    templates, specs = {}, []
    for mv in plan.get("manual_vehicles", []):
        if mv["video"] not in videos_needed:
            continue
        info = video_info(mv["video"])
        cap = cv2.VideoCapture(str(info["path"]))
        ref, _ = read_frame_at(cap, int(round(mv["ref_t"] * info["fps"])), 0)    # cap baru: posisi 0
        cap.release()
        if ref is None:
            raise SystemExit(f"[MANUAL] Frame acuan {mv['video']} {mv['ref_t']} s tidak terbaca")
        x1, y1, x2, y2 = clip_box(mv["box"], info["W"], info["H"])
        templates[mv["id"]] = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)[y1:y2, x1:x2].copy()
        specs.append(mv)
    return specs, templates


def _build_outputs(out: Path, plan: dict, forced: set) -> None:
    """Tahap 2: dari SEMUA cache di folder ini -> label, antrean, preview, CSV. Tanpa model."""
    started = time.perf_counter()
    records = []
    for p in sorted((out / "_cache").glob("*.json")):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"[CACHE] {p.name} rusak, dilewati (jalankan extract lagi)")
            continue
        if not (out / "images" / c["split"] / f"{c['name']}.jpg").exists():
            print(f"[CACHE] {c['name']}: gambar hilang, dilewati (jalankan extract lagi)")
            continue
        records.append(c)
    if not records:
        print("[SELESAI] Belum ada frame di folder ini.")
        return
    records.sort(key=lambda r: (r["video"], r["t"]))

    specs, templates = _load_templates(plan, {r["video"] for r in records})
    for r in records:
        manual = []
        active = [mv for mv in specs if mv["video"] == r["video"] and mv["start"] <= r["t"] <= mv["end"]]
        if active:
            gray = cv2.imread(str(out / "images" / r["split"] / f"{r['name']}.jpg"), cv2.IMREAD_GRAYSCALE)
            for mv in active:
                box, score = refine_static_box(gray, templates[mv["id"]], clip_box(mv["box"], r["W"], r["H"]))
                manual.append({"id": mv["id"], "cls": CLS_ID[mv["cls"]], "box": [float(v) for v in box],
                               "score": score, "status": "ok" if score >= MATCH_OK else "cek_oklusi",
                               "conf": 1.0, "src": "manual"})
        analyse_frame(r, manual)

    # Seragamkan kelas kendaraan diam per VIDEO (train + val bersama), tandai kandidat diam
    harmonized = []
    for v in sorted({r["video"] for r in records}):
        harmonized += harmonize([r for r in records if r["video"] == v and r["prelabel"]])
    static = static_candidates(records)
    for r in records:
        r["static_idx"] = {ci for name, ci in static if name == r["name"]}

    # ── Antrean review ──
    queue: Dict[str, Dict[str, List[str]]] = {r["name"]: {} for r in records}

    def q(r, why, detail):
        queue[r["name"]].setdefault(why, []).append(detail)

    for r, d, old_cls, n, tally, unsure in harmonized:
        q(r, "kelas_diseragamkan_RAGU" if unsure else "kelas_diseragamkan",
          f"{CLASSES[old_cls]} {d['conf']:.2f} {box_txt(d['box'])} -> {CLASSES[d['cls']]} "
          f"(kendaraan diam, {n} frame; suara {tally})")
    for r in records:
        for m in r["manual"]:
            if m["status"] != "ok":
                q(r, "manual_cek_oklusi", f"{m['id']} skor template {m['score']:.2f} < {MATCH_OK}")
        for note in plan.get("notes", []):
            if note["video"] == r["video"] and note["start"] <= r["t"] <= note["end"]:
                q(r, "catatan" if note["end"] - note["start"] <= CATATAN_SPESIFIK_S else "catatan_umum", note["text"])
        if not r["prelabel"]:
            q(r, "label_dari_nol", "split tanpa pre-label")
            continue
        if not r["labels"] and not r["manual"]:
            q(r, "pre_label_kosong", "tidak ada kotak >= 0,25")
        for g in r["removed"]:
            d, k = g["det"], g["partner"]
            ktxt = f"{CLASSES[k['cls']]} {k.get('conf', 1.0):.2f} {box_txt(k['box'])}"
            if k.get("src") == "manual":
                ktxt = f"MANUAL {k['id']}"
            why = g["why"]
            if why == "duplikat_kelas":
                why = "duplikat_kelas" if max(d["conf"], k["conf"]) >= PRELABEL_CONF else "duplikat_kelas_lemah"
            elif why == "potongan":
                why = "potongan_dihapus"
            extra = f" IoU {g['iou']:.2f}" if "iou" in g else ""
            q(r, why, f"dibuang {CLASSES[d['cls']]} {d['conf']:.2f} {box_txt(d['box'])}, tetap: {ktxt}{extra}")
        for small, big in r["nested"]:
            q(r, "kotak_bersarang", f"{CLASSES[small['cls']]} {small['conf']:.2f} {box_txt(small['box'])} di dalam "
                                    f"{'MANUAL ' + big['id'] if big['src'] == 'manual' else CLASSES[big['cls']]} "
                                    f"{big['conf']:.2f} {box_txt(big['box'])}")
        for ci, d in enumerate(r["cands"]):
            static_c = ci in r["static_idx"]
            if d["overlap"]:
                why = "kandidat_tumpang_diam" if static_c else "kandidat_tumpang_lewat"
            else:
                why = "kandidat_diam" if static_c else "kandidat_lemah"
            d["jenis"] = why.replace("kandidat_", "")
            q(r, why, f"{CLASSES[d['cls']]} {d['conf']:.2f} {box_txt(d['box'])}")

    queue_rows = []
    for r in records:
        for why, details in queue[r["name"]].items():
            prio, act = ACTIONS[why]
            queue_rows.append({"prioritas": prio, "image": r["name"], "split": r["split"], "t_sec": r["t"],
                               "alasan": why, "detail": " | ".join(details), "tindakan": act})
    queue_rows.sort(key=lambda x: (x["prioritas"], SPLITS.index(x["split"]), x["image"], x["alasan"]))
    prio_of = {}
    for row in queue_rows:
        prio_of[row["image"]] = min(prio_of.get(row["image"], 9), row["prioritas"])

    # ── Label: putuskan dulu (tanpa menimpa hasil review), catat sha1, baru tulis ──
    # prelabel_sha1.csv menyimpan sha1 pre-label terakhir + riwayat sha1 yang pernah ditulis tool.
    # File label yang isinya cocok dengan salah satunya = belum disentuh manusia -> boleh diperbarui.
    # CSV ditulis SEBELUM label, jadi run yang terputus di tengah tetap mengenali labelnya sendiri.
    sha_prev: Dict[str, dict] = {}
    for row in read_csv(out / "review" / "prelabel_sha1.csv"):
        hist = {h for h in (row.get("riwayat") or "").split(";") if h} | {row["sha1"]}
        sha_prev[row["image"]] = {"sha1": row["sha1"], "hist": hist}
    backup = out / "backup" / time.strftime("%Y%m%d_%H%M%S")
    plan_lbl, sha_rows = {}, []
    n_written = n_kept = n_same = 0
    for r in records:
        W, H, name, split = r["W"], r["H"], r["name"], r["split"]
        if not (r["prelabel"] or r["manual"]):
            plan_lbl[name] = ("dari_nol", None)
            continue
        lines = [yolo_line(m["cls"], m["box"], W, H) for m in r["manual"]]
        lines += [yolo_line(d["cls"], d["box"], W, H) for d in r["labels"]]
        lines = [x for x in lines if x]
        text = "\n".join(lines) + ("\n" if lines else "")
        new_sha, prev = sha1_text(text), sha_prev.get(name, {"sha1": "", "hist": set()})
        lbl_path = out / "labels" / split / f"{name}.txt"
        cur_sha = sha1_text(lbl_path.read_text(encoding="utf-8-sig")) if lbl_path.exists() else None
        if cur_sha == new_sha:
            action = ("ditulis", None)
            n_same += 1
        elif cur_sha is None or cur_sha in prev["hist"] or name in forced:
            action = ("ditulis", text)
            n_written += 1
        else:                                          # sudah diubah reviewer -> JANGAN ditimpa
            action = ("dipertahankan_review", None)
            n_kept += 1
        plan_lbl[name] = action
        keep_sha = new_sha if action[0] == "ditulis" else prev["sha1"]
        hist = sorted(prev["hist"] | ({new_sha} if action[0] == "ditulis" else set()))
        if keep_sha:
            sha_rows.append({"image": name, "split": split, "sha1": keep_sha, "riwayat": ";".join(hist)})
    write_csv(out / "review" / "prelabel_sha1.csv", SHA_FIELDS, sorted(sha_rows, key=lambda x: x["image"]))

    manifest, manual_rows, cand_rows, gone_rows, raw_lines = [], [], [], [], []
    for r in records:
        W, H, name, split = r["W"], r["H"], r["name"], r["split"]
        status, text = plan_lbl[name]
        lbl_path = out / "labels" / split / f"{name}.txt"
        if text is not None:
            if lbl_path.exists() and name in forced:
                (backup / "labels" / split).mkdir(parents=True, exist_ok=True)
                shutil.copy2(lbl_path, backup / "labels" / split / lbl_path.name)
            _atomic_write_text(lbl_path, text)

        img = cv2.imread(str(out / "images" / split / f"{name}.jpg"), cv2.IMREAD_COLOR)
        p1 = sorted(w for w in queue[name] if ACTIONS[w][0] == 1)
        ok, enc = cv2.imencode(".jpg", draw_preview(img, r, p1), [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
        if ok:
            _atomic_write_bytes(out / "review" / "preview" / split / f"{name}.jpg", enc.tobytes(), durable=False)
        del img, enc

        manifest.append({"image": name, "split": split, "video": r["video"], "t_sec": r["t"], "frame": r["frame"],
                         "width": W, "height": H, "prelabel": int(r["prelabel"]), "model": r.get("model", ""),
                         "imgsz": r.get("imgsz", 0), "label_file": status, "n_label": len(r["labels"]),
                         "n_manual": len(r["manual"]), "n_kandidat": len(r["cands"]),
                         "n_dibuang": len(r["removed"]), "prioritas": prio_of.get(name, "")})
        for m in r["manual"]:
            x1, y1, x2, y2 = clip_box(m["box"], W, H)
            manual_rows.append({"image": name, "split": split, "vehicle_id": m["id"], "cls": CLASSES[m["cls"]],
                                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                "match_score": f"{m['score']:.3f}", "status": m["status"]})
        for d in r["cands"]:
            x1, y1, x2, y2 = clip_box(d["box"], W, H)
            cand_rows.append({"image": name, "split": split, "jenis": d.get("jenis", ""), "cls": CLASSES[d["cls"]],
                              "conf": f"{d['conf']:.3f}", "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        for g in r["removed"]:
            d, k = g["det"], g["partner"]
            x1, y1, x2, y2 = clip_box(d["box"], W, H)
            gone_rows.append({"image": name, "split": split, "alasan": g["why"], "cls": CLASSES[d["cls"]],
                              "conf": f"{d['conf']:.3f}", "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                              "pengganti": (f"MANUAL {k['id']}" if k.get("src") == "manual" else
                                            f"{CLASSES[k['cls']]} {k['conf']:.2f} {box_txt(k['box'])}")})
        raw_lines.append(json.dumps({"image": name, "split": split, "t": r["t"], "model": r.get("model", ""),
                                     "imgsz": r.get("imgsz", 0),
                                     "dets": [{"cls": CLASSES[d["cls"]], "conf": d["conf"], "xyxy": d["box"]}
                                              for d in r["dets"]]}))

    key = lambda x: (SPLITS.index(x["split"]), x["image"])
    write_csv(out / "manifest.csv", MANIFEST_FIELDS, sorted(manifest, key=key))
    write_csv(out / "manual_boxes.csv", MANUAL_FIELDS, sorted(manual_rows, key=key))
    write_csv(out / "review" / "review_queue.csv", QUEUE_FIELDS, queue_rows, excel=True)
    write_csv(out / "review" / "candidates.csv", CAND_FIELDS, sorted(cand_rows, key=key), excel=True)
    write_csv(out / "review" / "dihapus.csv", GONE_FIELDS, sorted(gone_rows, key=key), excel=True)
    _atomic_write_text(out / "review" / "prelabel_raw.jsonl", "\n".join(raw_lines) + "\n")
    _atomic_write_text(out / "review" / "ANTREAN_REVIEW.txt", _queue_text(out, records, queue_rows), "utf-8-sig")

    # ── Ringkasan ──
    print(f"\n[SELESAI] {len(records)} frame di {out}  (tahap 2: {time.perf_counter() - started:.0f} s)")
    for split in SPLITS:
        rs = [r for r in records if r["split"] == split]
        if not rs:
            continue
        per_cls = [0] * len(CLASSES)
        for r in rs:
            for d in r["labels"] + r["manual"]:
                per_cls[d["cls"]] += 1
        p1 = sum(1 for r in rs if prio_of.get(r["name"]) == 1)
        print(f"  {split:<5} {len(rs):>4} frame | kotak " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, per_cls)) +
              f" | manual {sum(len(r['manual']) for r in rs)} | prioritas-1 {p1} frame")
    gone = {}
    for r in records:
        for g in r["removed"]:
            gone[g["why"]] = gone.get(g["why"], 0) + 1
    print(f"  dibuang otomatis (semua di antrean + review\\dihapus.csv): "
          + (", ".join(f"{k} {v}" for k, v in sorted(gone.items())) or "tidak ada")
          + f" | bersarang ditandai: {sum(len(r['nested']) for r in records)}"
          + f" | kelas diseragamkan: {len(harmonized)} | kandidat lemah: {len(cand_rows)}")
    print(f"  label: {n_written} ditulis/diperbarui, {n_same} tidak berubah, "
          f"{n_kept} DIPERTAHANKAN (sudah diubah reviewer)")
    print(f"\nLangkah berikutnya: baca {out / 'review' / 'PANDUAN_REVIEW.txt'}\n"
          f"  lalu kerjakan {out / 'review' / 'ANTREAN_REVIEW.txt'}, kemudian 'check' dan 'pack'.")


def _queue_text(out: Path, records: List[dict], rows: List[dict]) -> str:
    lines = [f"ANTREAN REVIEW - {out}", f"Dibuat {time.strftime('%Y-%m-%d %H:%M')}. Panduan: review\\PANDUAN_REVIEW.txt",
             "Untuk tiap frame: buka review\\preview\\<split>\\<frame>.jpg di Photos, lalu perbaiki",
             "labels\\<split>\\<frame>.txt di labelImg sesuai TINDAKAN.", ""]
    by_prio: Dict[int, Dict[str, List[dict]]] = {}
    for row in rows:
        by_prio.setdefault(row["prioritas"], {}).setdefault(row["image"], []).append(row)
    titles = {1: "PRIORITAS 1 - wajib, kerjakan dulu", 2: "PRIORITAS 2 - periksa", 3: "PRIORITAS 3 - info"}
    flagged = set()
    for prio in sorted(by_prio):
        frames = by_prio[prio]
        lines.append(f"=== {titles.get(prio, prio)}: {len(frames)} frame ===")
        for image, rs in sorted(frames.items(), key=lambda kv: (SPLITS.index(kv[1][0]["split"]), kv[0])):
            flagged.add(image)
            lines.append(f"{rs[0]['split']}/{image}  (t = {rs[0]['t_sec']} s)")
            for row in rs:
                lines.append(f"   - {row['alasan']}: {row['detail']}")
                lines.append(f"     TINDAKAN: {row['tindakan']}")
        lines.append("")
    rest = [r for r in records if r["name"] not in flagged]
    lines.append(f"=== Frame tanpa tanda: {len(rest)} - tetap dilihat sekali di labelImg ===")
    lines += [f"{r['split']}/{r['name']}" for r in rest]
    return "\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════
# CHECK & PACK
# ══════════════════════════════════════════════════════════════

def cmd_check(args) -> int:
    out = Path(args.out)
    if not (out / "manifest.csv").exists():
        print(f"[CHECK] {out / 'manifest.csv'} tidak ada: jalankan 'extract' dulu.")
        return 1
    manifest = {r["image"]: r for r in read_csv(out / "manifest.csv")}
    plan     = json.loads((out / "plan_used.json").read_text(encoding="utf-8")) \
        if (out / "plan_used.json").exists() else DEFAULT_PLAN
    holdout  = {Path(v).stem for v in plan.get("holdout_videos", [])}
    sha_old  = {r["image"]: r["sha1"] for r in read_csv(out / "review" / "prelabel_sha1.csv")}
    external = {r["gambar"] for r in read_csv(out / "review" / "external_review.csv")}   # tools/import_external_dataset.py
    errors, warns, lines = [], [], []
    stats, labels_by_image, n_external = {}, {}, 0

    if (out / "classes.txt").exists():
        names = [l.strip() for l in (out / "classes.txt").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        if names != CLASSES:
            errors.append(f"{out / 'classes.txt'}: kelas {names} != {CLASSES}")
    for split in SPLITS:
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        cls_file = lbl_dir / "classes.txt"
        if cls_file.exists():
            names = [l.strip() for l in cls_file.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
            if names != CLASSES:
                errors.append(f"{cls_file}: kelas {names} != {CLASSES} (kelas baru diketik di labelImg?)")
        st = {"gambar": 0, "kotak": [0] * len(CLASSES), "kosong": 0, "belum_dilabel": 0, "tak_disentuh": 0}
        for img in sorted(img_dir.glob("*.jpg")):
            name, st["gambar"] = img.stem, st["gambar"] + 1
            row = manifest.get(name)
            if row is None:
                if name in external and split == "train":
                    n_external += 1               # dataset publik: diringkas jadi satu peringatan di bawah
                else:
                    warns.append(f"{split}/{img.name}: tidak ada di manifest.csv (gambar dari luar tool?)")
                if name in external and split != "train":
                    errors.append(f"KEBOCORAN: {img.name} (dataset publik) ada di {split}; hanya train yang boleh")
                im = cv2.imread(str(img))
                W, H = (im.shape[1], im.shape[0]) if im is not None else (1280, 720)
            else:
                W, H = int(row["width"]), int(row["height"])
                if row["split"] != split:
                    errors.append(f"KEBOCORAN: {img.name} ada di {split}, manifest: {row['split']}")
            if name.rsplit("_t", 1)[0] in holdout and split != "test":
                errors.append(f"KEBOCORAN: {img.name} dari video holdout ada di {split}")
            lbl = lbl_dir / f"{name}.txt"
            if not lbl.exists():
                st["belum_dilabel"] += 1
                (warns if args.allow_empty else errors).append(f"{split}/{name}: belum ada file label")
                continue
            boxes, errs = parse_label(lbl, W, H)
            errors += [f"{split}/{lbl.name} {e}" for e in errs]
            labels_by_image[name] = boxes
            if sha_old.get(name) == sha1_text(lbl.read_text(encoding="utf-8-sig")):
                st["tak_disentuh"] += 1
            if not boxes:
                st["kosong"] += 1
                (warns if args.allow_empty else errors).append(
                    f"{split}/{name}: label kosong (semua frame rencana berisi kendaraan; pakai --allow-empty bila memang benar)")
            for c, b in boxes:
                st["kotak"][c] += 1
                if b[2] - b[0] < CHECK_MIN_PX or b[3] - b[1] < CHECK_MIN_PX:
                    warns.append(f"{split}/{name}: kotak {CLASSES[c]} sangat kecil ({b[2] - b[0]:.0f}x{b[3] - b[1]:.0f} px)")
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    v = iou(boxes[i][1], boxes[j][1])
                    m = iom(boxes[i][1], boxes[j][1])
                    if v >= CHECK_DUP_IOU:
                        warns.append(f"{split}/{name}: kotak ganda? {CLASSES[boxes[i][0]]} & "
                                     f"{CLASSES[boxes[j][0]]} IoU {v:.2f}")
                    elif m >= NEST_IOM and boxes[i][0] in FOUR_WHEEL and boxes[j][0] in FOUR_WHEEL:
                        warns.append(f"{split}/{name}: kotak bersarang {CLASSES[boxes[i][0]]} & "
                                     f"{CLASSES[boxes[j][0]]} (IoM {m:.2f}, IoU {v:.2f}): benar hanya bila "
                                     f"kendaraan lain di belakang, bukan potongan kendaraan yang sama")
        for lbl in sorted(lbl_dir.glob("*.txt")):
            if lbl.name != "classes.txt" and not (img_dir / f"{lbl.stem}.jpg").exists():
                warns.append(f"{split}/{lbl.name}: file label tanpa gambar (diabaikan Ultralytics)")
        stats[split] = st
    for name, row in manifest.items():
        if not (out / "images" / row["split"] / f"{name}.jpg").exists():
            errors.append(f"{row['split']}/{name}: ada di manifest tetapi gambarnya hilang")
    stray = [p for p in out.rglob("*.tmp") if p.is_file()]
    if stray:
        warns.append(f"{len(stray)} file .tmp sisa run yang terputus (aman dihapus), mis. {stray[0]}")

    # Kendaraan manual masih ada & kelasnya tetap
    for row in read_csv(out / "manual_boxes.csv"):
        boxes = labels_by_image.get(row["image"])
        if boxes is None:
            continue
        mb = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
        best = max(boxes, key=lambda cb: iou(cb[1], mb), default=None)
        if best is None or iou(best[1], mb) < 0.5:
            warns.append(f"{row['split']}/{row['image']}: kotak manual {row['vehicle_id']} hilang / bergeser jauh "
                         f"(benar hanya bila kendaraan tertutup)")
        elif CLASSES[best[0]] != row["cls"]:
            warns.append(f"{row['split']}/{row['image']}: {row['vehicle_id']} berkelas {CLASSES[best[0]]}, "
                         f"rencana {row['cls']}")

    # Kelas kendaraan DIAM konsisten antar-frame (per video, train + val + test): kelas yang
    # berganti car/truck/bus adalah penyebab LID ganda di aplikasi, jadi jangan diajarkan.
    by_video: Dict[str, List[Tuple[str, int, list]]] = {}
    if n_external:
        warns.insert(0, f"train: {n_external} gambar ext_* dari dataset publik (review/external_review.csv), tidak ada di "
                        f"manifest.csv: normal; pastikan semuanya sudah direview")
    for name, boxes in labels_by_image.items():
        if name in external:
            continue                              # bukan frame video: tidak ada kendaraan diam antar-frame
        for c, b in boxes:
            if c in FOUR_WHEEL:
                by_video.setdefault(name.rsplit("_t", 1)[0], []).append((name, c, b))
    for video, items in sorted(by_video.items()):
        clusters = []
        for name, c, b in sorted(items, key=lambda x: x[0]):
            for cl in clusters:
                if name not in cl["frames"] and iou(b, cl["ref"]) >= HARMONIZE_IOU:
                    break
            else:
                cl = {"ref": b, "frames": {}}
                clusters.append(cl)
            cl["frames"][name] = c
        for cl in clusters:
            if len(cl["frames"]) < CHECK_CLS_MIN_FRAMES:
                continue
            per_cls: Dict[int, List[str]] = {}
            for name, c in cl["frames"].items():
                per_cls.setdefault(c, []).append(name)
            if len(per_cls) > 1:
                x1, y1, x2, y2 = (int(v) for v in cl["ref"])
                warns.append(f"{video}: kendaraan diam [{x1},{y1},{x2},{y2}] berkelas tidak konsisten: " +
                             "; ".join(f"{CLASSES[c]} x{len(n)} (mis. {sorted(n)[0]})"
                                       for c, n in sorted(per_cls.items(), key=lambda kv: -len(kv[1]))))

    lines.append("Ringkasan per split:")
    for split, st in stats.items():
        lines.append(f"  {split:<5} {st['gambar']:>4} gambar | " +
                     ", ".join(f"{c} {n}" for c, n in zip(CLASSES, st["kotak"])) +
                     f" | kosong {st['kosong']} | belum dilabel {st['belum_dilabel']}"
                     f" | sama persis dengan pre-label {st['tak_disentuh']}")
    lines.append(f"ERROR: {len(errors)}")
    lines += [f"  {e}" for e in errors]
    lines.append(f"PERINGATAN: {len(warns)}")
    lines += [f"  {w}" for w in warns]
    report = "\n".join(lines)
    _atomic_write_text(out / "review" / "check_report.txt", report + "\n", "utf-8-sig")
    shown = lines[:len(stats) + 1] + lines[len(stats) + 1:][:60]
    print("\n".join(shown))
    if len(lines) > len(shown):
        print(f"  ... selengkapnya di {out / 'review' / 'check_report.txt'}")
    print("[CHECK] " + ("GAGAL: perbaiki semua ERROR." if errors else "OK (baca peringatan di atas)."))
    return 1 if errors else 0


def cmd_pack(args) -> int:
    rc = cmd_check(args)
    if rc and not args.ignore_errors:
        print("[PACK] Dibatalkan karena check gagal (--ignore-errors untuk memaksa).")
        return rc
    out = Path(args.out)
    zip_path = Path(args.zip) if args.zip else out.with_suffix(".zip")
    tmp = zip_path.with_name(f".{zip_path.name}.{os.getpid()}.tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w") as z:
        for rel in ("data.yaml", "classes.txt", "manifest.csv", "manual_boxes.csv", "plan_used.json",
                    "review/check_report.txt", "review/review_queue.csv", "review/prelabel_raw.jsonl",
                    "review/dihapus.csv", "review/candidates.csv", "review/external_review.csv",
                    "review/external_sources.csv", "review/external_boxes.csv"):
            if (out / rel).exists():
                z.write(out / rel, rel, compress_type=zipfile.ZIP_DEFLATED)
        for split in SPLITS:
            for img in sorted((out / "images" / split).glob("*.jpg")):
                z.write(img, f"images/{split}/{img.name}", compress_type=zipfile.ZIP_STORED)
                lbl = out / "labels" / split / f"{img.stem}.txt"
                if lbl.exists():
                    z.write(lbl, f"labels/{split}/{lbl.name}", compress_type=zipfile.ZIP_DEFLATED)
                n += 1
    os.replace(tmp, zip_path)
    print(f"[PACK] {n} gambar + label -> {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB). "
          f"Unggah ke Google Drive: MyDrive/FT_PARKIR/finetune_data.zip")
    return 0


# ══════════════════════════════════════════════════════════════
# COMPARE: dua model, setelan aplikasi, frame val / test
# ══════════════════════════════════════════════════════════════

def eval_frame(preds: List[dict], gt: Optional[List[Tuple[int, list]]]) -> dict:
    """
    Sama dengan sel perbandingan di notebook: prediksi diurutkan conf, dicocokkan ke kotak
    ground truth dengan IoU >= 0,5. Kotak kedua pada GT yang sama = duplikat (LID ganda di
    aplikasi), tanpa pasangan = FP.
    """
    res = {"tp": 0, "fp": 0, "dup": 0, "cls_ok": 0, "gt": 0, "matched": {}}
    if gt is None:
        return res
    res["gt"] = len(gt)
    for p in sorted(preds, key=lambda d: -d["conf"]):
        ious = [iou(p["box"], gb) for _, gb in gt]
        gi = int(np.argmax(ious)) if ious else -1
        if gi < 0 or ious[gi] < EVAL_MATCH_IOU:
            res["fp"] += 1
        elif gi in res["matched"]:
            res["dup"] += 1
        else:
            res["matched"][gi] = p["cls"]
    res["tp"] = len(res["matched"])
    res["cls_ok"] = sum(gt[gi][0] == c for gi, c in res["matched"].items())
    return res


def manual_hit(preds: List[dict], gt: Optional[List[Tuple[int, list]]], mbox: list, cls_name: str):
    """
    Kendaraan target (pickup / buggy) di satu frame. Bila label sudah ada, acuannya kotak
    label yang cocok dengan kotak manual (tidak ada = dihapus reviewer karena tertutup ->
    frame tidak dihitung). Return None atau (terdeteksi, kelas_benar).
    """
    ref = mbox
    if gt is not None:
        ious = [iou(gb, mbox) for _, gb in gt]
        if not ious or max(ious) < 0.5:
            return None
        ref = gt[int(np.argmax(ious))][1]
    best = max(preds, key=lambda d: iou(d["box"], ref), default=None)
    if best is None or iou(best["box"], ref) < EVAL_MATCH_IOU:
        return (False, False)
    return (True, CLASSES[best["cls"]] == cls_name)


def _differ(a: List[dict], b: List[dict]) -> bool:
    left = list(b)
    for d in a:
        m = next((x for x in left if x["cls"] == d["cls"] and iou(x["box"], d["box"]) >= EVAL_MATCH_IOU), None)
        if m is None:
            return True
        left.remove(m)
    return bool(left)


def _draw_panel(img, preds, gt, title):
    vis = img.copy()
    for _, gb in gt or []:
        _dashed_rect(vis, gb, (255, 255, 255), 1)
    for d in preds:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), CLS_COLOR[d["cls"]], 2)
        _text(vis, f"{CLASSES[d['cls']]} {d['conf']:.2f}", (x1, y1 - 4), CLS_COLOR[d["cls"]], 0.5, min_y=14)
    _text(vis, title, (12, 36), (255, 255, 255), 1.0, 2, min_y=0)
    return vis


def cmd_compare(args) -> int:
    out = Path(args.out)
    manifest = [r for r in read_csv(out / "manifest.csv") if r["split"] in args.splits]
    if not manifest:
        print(f"[COMPARE] Tidak ada frame split {args.splits} di {out / 'manifest.csv'}.")
        return 1
    if args.limit:
        keep = {f["name"] for f in limit_frames([{"name": r["image"], "video": r["video"], "split": r["split"],
                                                    "t": int(r["t_sec"])} for r in manifest], args.limit)}
        manifest = [r for r in manifest if r["image"] in keep]
    old_path, new_path = _resolve(args.old), _resolve(args.new)
    est = len(manifest) * (EST_APP_S.get(old_path.suffix.lower(), 1.9) + EST_APP_S.get(new_path.suffix.lower(), 1.9))
    print(f"[COMPARE] {len(manifest)} frame ({', '.join(args.splits)}), {old_path.name} vs {new_path.name}, "
          f"imgsz {APP_IMGSZ} conf {APP_CONF} iou {APP_IOU} (setelan aplikasi); perkiraan mini PC ~{est / 60:.0f} menit.")
    models = {"lama": load_model(old_path), "baru": load_model(new_path)}
    manual: Dict[str, List[dict]] = {}
    for row in read_csv(out / "manual_boxes.csv"):
        manual.setdefault(row["image"], []).append(row)
    tag_name = lambda p: p.name.replace(".", "_")                 # best_onnx_vs_best_ft1_onnx
    rep_dir = Path(args.report_dir) if args.report_dir else out / "compare" / f"{tag_name(old_path)}_vs_{tag_name(new_path)}"
    (rep_dir / "berbeda").mkdir(parents=True, exist_ok=True)

    agg: Dict[Tuple[str, str], dict] = {}
    targets: Dict[Tuple[str, str], List[int]] = {}
    rows, n_diff, t0 = [], 0, time.perf_counter()
    for i, r in enumerate(manifest, 1):
        name, split = r["image"], r["split"]
        img = cv2.imread(str(out / "images" / split / f"{name}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[COMPARE] {name}: gambar tidak terbaca, dilewati")
            continue
        H, W = img.shape[:2]
        lbl = out / "labels" / split / f"{name}.txt"
        gt = parse_label(lbl, W, H)[0] if lbl.exists() else None
        preds, row = {}, {"image": name, "split": split, "label": "ada" if gt is not None else "belum"}
        for tag, m in models.items():
            p = predict(m, img, APP_IMGSZ, APP_CONF, APP_IOU, args.device)
            preds[tag] = p
            ev = eval_frame(p, gt)
            a = agg.setdefault((split, tag), {"frame": 0, "kotak": [0] * len(CLASSES), "gt": 0, "tp": 0,
                                              "fp": 0, "dup": 0, "cls_ok": 0, "frame_gt": 0})
            a["frame"] += 1
            a["frame_gt"] += gt is not None
            for d in p:
                a["kotak"][d["cls"]] += 1
            for k in ("gt", "tp", "fp", "dup", "cls_ok"):
                a[k] += ev[k]
            for c in range(len(CLASSES)):
                row[f"{tag}_{CLASSES[c]}"] = sum(1 for d in p if d["cls"] == c)
            row.update({f"{tag}_tp": ev["tp"], f"{tag}_fp": ev["fp"], f"{tag}_dup": ev["dup"]})
            for mrow in manual.get(name, []):
                hit = manual_hit(p, gt, [float(mrow[k]) for k in ("x1", "y1", "x2", "y2")], mrow["cls"])
                if hit is None:
                    continue
                t = targets.setdefault((mrow["vehicle_id"], tag), [0, 0, 0])
                t[0] += hit[0]
                t[1] += hit[1]
                t[2] += 1
                row[f"{tag}_{mrow['vehicle_id']}"] = ("kelas benar" if hit[1] else "kelas lain") if hit[0] else "TIDAK"
        if gt is not None:
            row["gt_total"] = len(gt)
        diff = _differ(preds["lama"], preds["baru"])
        row["berbeda"] = int(diff)
        if diff:
            n_diff += 1
            panels = [_draw_panel(img, preds["lama"], gt, f"LAMA {old_path.name}"),
                      _draw_panel(img, preds["baru"], gt, f"BARU {new_path.name}")]
            panels = [cv2.resize(pn, (W // 2 * 3 // 2, H // 2 * 3 // 2), interpolation=cv2.INTER_AREA) for pn in panels]
            ok, enc = cv2.imencode(".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                _atomic_write_bytes(rep_dir / "berbeda" / f"{name}.jpg", enc.tobytes(), durable=False)
        rows.append(row)
        if i % 10 == 0 or i == len(manifest):
            el = time.perf_counter() - t0
            print(f"[COMPARE] {i}/{len(manifest)} frame, {el / 60:.1f} menit", flush=True)

    lines = [f"Perbandingan {old_path.name} (lama) vs {new_path.name} (baru) - imgsz {APP_IMGSZ}, conf {APP_CONF}, "
             f"iou {APP_IOU} (setelan aplikasi, deteksi saja tanpa tracker)", f"Folder: {out}", ""]
    for split in args.splits:
        for tag in ("lama", "baru"):
            a = agg.get((split, tag))
            if not a:
                continue
            s = (f"{split:<5} {tag:<4} {a['frame']:>3} frame | kotak " +
                 ", ".join(f"{c} {n}" for c, n in zip(CLASSES, a["kotak"])))
            if a["frame_gt"]:
                s += (f" | recall {a['tp'] / max(1, a['gt']):.3f} | kelas benar {a['cls_ok'] / max(1, a['tp']):.3f}"
                      f" | FP/frame {a['fp'] / a['frame_gt']:.2f} | duplikat/frame {a['dup'] / a['frame_gt']:.2f}"
                      f" (label {a['frame_gt']} frame)")
            else:
                s += " | belum ada label: recall/FP tidak dihitung"
            lines.append(s)
    if targets:
        lines += ["", "Kendaraan target (frame val input1/input3 = IN-SAMPLE, sama adegan dengan data latih):"]
        for vid in sorted({k[0] for k in targets}):
            for tag in ("lama", "baru"):
                det, ok, tot = targets.get((vid, tag), [0, 0, 0])
                lines.append(f"  {vid:<13} {tag:<4} terdeteksi {det}/{tot}, kelas sesuai rencana {ok}/{tot}")
    lines += ["", f"Frame dengan deteksi berbeda: {n_diff} (gambar berdampingan di {rep_dir / 'berbeda'})"]
    report = "\n".join(lines)
    print("\n" + report)
    _atomic_write_text(rep_dir / "ringkasan.txt", report + "\n", "utf-8-sig")
    head = ["image", "split", "label", "gt_total", "berbeda"]
    rest = sorted({k for r in rows for k in r} - set(head), key=lambda k: (not k.startswith("lama_"), k))
    fields = head + rest
    write_csv(rep_dir / "per_frame.csv", fields, rows, excel=True)
    print(f"[COMPARE] Ringkasan: {rep_dir / 'ringkasan.txt'}  |  per frame: {rep_dir / 'per_frame.csv'}")
    return 0


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=str(ROOT / "finetune_data"),
                        help="Folder dataset (default: <root project>/finetune_data)")
    ap  = argparse.ArgumentParser(description="Dataset fine-tune best.pt dari input1-4 (format YOLO, 4 kelas).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", parents=[common], help="Ambil frame + pre-label + kotak manual + bahan review")
    ex.add_argument("--plan", default=None, help="File JSON rencana (default: rencana bawaan; lihat --dump-plan)")
    ex.add_argument("--dump-plan", action="store_true", help="Cetak rencana bawaan (JSON) lalu keluar")
    ex.add_argument("--model", default=None,
                    help="Model pre-label: best.onnx (default bila onnxruntime terpasang) atau best.pt. "
                         "Hanya model ini; tidak ada model lain yang dipakai / diunduh")
    ex.add_argument("--imgsz", type=int, default=1280,
                    help="imgsz pre-label (default 1280 = ukuran latih best.pt; kendaraan kecil lebih banyak "
                         "tertangkap). Tidak memengaruhi aplikasi (tetap 960)")
    ex.add_argument("--device", default=None, help="Perangkat Ultralytics (default: otomatis, mis. cpu / 0)")
    ex.add_argument("--prelabel-splits", nargs="*", default=["train", "val"], choices=SPLITS,
                    help="Split yang di-pre-label (default: train val; test dilabel dari nol)")
    ex.add_argument("--splits", nargs="*", default=list(SPLITS), choices=SPLITS,
                    help="Hanya proses split ini (default: semua)")
    ex.add_argument("--videos", nargs="*", default=None, help="Hanya proses video ini (mis. input3 atau input3.mp4)")
    ex.add_argument("--limit", type=int, default=0,
                    help="Uji kecil: maksimum N frame per segmen (video+split), diambil merata")
    ex.add_argument("--force", action="store_true",
                    help="Proses ulang frame terpilih walau sudah ada (label lama disalin ke backup/ dulu)")
    ex.add_argument("--dry-run", action="store_true", help="Hanya tampilkan jumlah frame dan perkiraan waktu")

    ck = sub.add_parser("check", parents=[common], help="Periksa label setelah review")
    ck.add_argument("--allow-empty", action="store_true",
                    help="Label kosong / belum ada hanya peringatan, bukan error")

    pk = sub.add_parser("pack", parents=[common], help="check, lalu kemas menjadi zip untuk Google Drive")
    pk.add_argument("--allow-empty", action="store_true")
    pk.add_argument("--zip", default=None, help="Path zip (default: <out>.zip)")
    pk.add_argument("--ignore-errors", action="store_true", help="Tetap kemas walau check gagal")

    cp = sub.add_parser("compare", parents=[common],
                        help="Bandingkan dua model pada frame val/test dengan setelan aplikasi (960 / 0,25 / 0,5)")
    cp.add_argument("--old", default="best.onnx", help="Model lama (default best.onnx)")
    cp.add_argument("--new", required=True, help="Model baru, mis. best_ft1.onnx")
    cp.add_argument("--splits", nargs="*", default=["val", "test"], choices=SPLITS)
    cp.add_argument("--limit", type=int, default=0, help="Uji kecil: maksimum N frame per segmen")
    cp.add_argument("--device", default=None)
    cp.add_argument("--report-dir", default=None, help="Folder laporan (default <out>/compare/<lama>_vs_<baru>)")
    return ap.parse_args()


def main() -> int:
    _safe_stdout()
    args = parse_args()
    try:
        return {"extract": cmd_extract, "check": cmd_check, "pack": cmd_pack, "compare": cmd_compare}[args.cmd](args)
    except KeyboardInterrupt:
        print("\n[DIHENTIKAN] File yang sudah selesai tetap utuh. Jalankan perintah yang sama lagi untuk melanjutkan.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
