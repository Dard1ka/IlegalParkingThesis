"""
tools/import_external_dataset.py
─────────────────────────────────────────────────────────────────
Memasukkan dataset PUBLIK yang sudah Anda unduh sendiri (format YOLO) ke
finetune_data\\images\\train + finetune_data\\labels\\train, supaya lolos
`python tools\\prepare_finetune_dataset.py check` dan langsung bisa `pack`.
Kelas aplikasi: 0 motorcycle, 1 car, 2 bus, 3 truck (pickup = truck).
Sumber terverifikasi, lisensi, sitasi, dan aturan wajib: tools/README_finetune.md bagian 10
"Data tambahan dari dataset publik". Tool ini TIDAK mengunduh apa pun.

Masukan: folder hasil ekstrak zip
  - export Roboflow "YOLOv11": data.yaml (names) + {train,valid,test}/{images,labels};
  - folder YOLO / Darknet tanpa data.yaml (mis. Thai TR1): gambar + .txt sefolder atau images/ +
    labels/; nama kelas lewat --classes (urutan = id kelas) atau classes.txt / obj.names.

Langkah:
  1. Kelas sumber dipetakan BERDASARKAN NAMA (tabel preset + --map). Nama yang dipakai di label tetapi
     tidak ada di tabel = ERROR, tidak ditebak. Target: motorcycle / car / bus / truck,
     "<kelas>?" (dipetakan + wajib review), "?" (kelas dari deteksi best.onnx + wajib review; tanpa
     deteksi -> gambar dilewati), "drop" (kotak dibuang).
  2. Filter; setiap file yang dilewati tercatat beserta alasannya (review/external_filter_<sumber>.csv):
     pola nama preset (thai_tr1: hanya camXX_), nama stok / sintetis, salinan augmentasi Roboflow
     (.rf.: satu per gambar asli), tanpa label / label rusak / tanpa kotak, --only-with, orientasi
     EXIF, sisi terpanjang < 500 px, mirip (dHash Hamming <= 6) gambar finetune_data di split MANA
     PUN, mirip gambar lain dari sumber yang sama, --max (sampling berjarak per kamera / prefiks).
  3. Lengkapi label dengan best.onnx (imgsz 1280, conf 0,25, iou 0,5 = pre-label extract): deteksi
     yang IoU < 0,3 terhadap SEMUA kotak yang ada ditambahkan ke label dan gambarnya masuk review;
     kotak asli ganda sekelas (IoU > 0,9) dibuang; kotak ganda / bersarang ditandai.
  4. Tulis ext_<sumber>_<nama asli>.jpg + .txt HANYA ke split train, tanpa menimpa file yang ada.
     review/external_review.csv (urut prioritas), review/external_sources.csv (URL, lisensi, sitasi),
     review/preview_external/*.jpg. Tidak ada file yang dihapus selain file sementara milik tool.

Bisa dilanjutkan: gambar yang sudah diimpor (sha1 file asli di external_review.csv) dilewati, dan
--max = jumlah TOTAL gambar dari sumber itu. Menghapus satu sumber: hapus sendiri
images\\train\\ext_<sumber>_*.jpg dan labels\\train\\ext_<sumber>_*.txt.

--holdout: set UJI EKSTERNAL (mis. pickup tampak depan / belakang dari kamera yang tidak pernah dilatih)
  ke finetune_ext_test\\images\\test + labels\\test, BUKAN ke finetune_data. Label = label sumber saja
  (tanpa bantuan best.onnx, supaya uji tidak condong ke model lama); dievaluasi dengan
  tools\\eval_external.py. Pisahkan per kamera: --groups (holdout) dan --exclude-groups (train) dengan
  daftar kamera yang sama. dHash selalu dicek silang ke finetune_data DAN finetune_ext_test.

Contoh (dari root project, environment aplikasi):
  python tools\\import_external_dataset.py --list-presets
  python tools\\import_external_dataset.py C:\\data_publik\\thai_tr1 --preset thai_tr1 ^
      --classes "car,bus,taxi,bike,pickup,truck,trailer" --only-with pickup --max 200 --dry-run
  python tools\\import_external_dataset.py C:\\data_publik\\pickup_overload --preset pickup_overload --max 150
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import re
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # juga saat dijalankan dengan `python -I`
import prepare_finetune_dataset as pfd        # helper + konstanta yang sama dengan extract / check
from prepare_finetune_dataset import CLASSES, CLS_ID, FOUR_WHEEL, ROOT, SPLITS, area, iom, iou


# ══════════════════════════════════════════════════════════════
# KONFIGURASI
# ══════════════════════════════════════════════════════════════
IMG_EXT   = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
JPEG_EXT  = {".jpg", ".jpeg"}
SRC_SPLIT = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}

PRED_CONF      = pfd.PRELABEL_CONF   # 0,25 = VEHICLE_CONF backend
PRED_IOU       = pfd.NMS_IOU         # 0,50 = IOU backend
PRED_IMGSZ     = 1280                # = imgsz latih best.pt dan pre-label extract (aplikasi tetap 960)
MIN_SIDE       = 500                 # sisi terpanjang minimum (px)
MAX_SIDE       = 1920                # gambar lebih besar diperkecil (latih 1280; zip tidak membengkak)
DHASH_MAX      = 6                   # Hamming <= ini = near-duplicate (sama dengan sel 4 notebook)
ADD_MAX_IOU    = 0.30                # deteksi dengan IoU < ini terhadap SEMUA kotak = kendaraan belum berlabel
DUP_SAME_IOU   = 0.90                # dua kotak asli sekelas dengan IoU > ini = kotak ganda, satu dibuang
MODEL_CLS_IOU  = 0.50                # deteksi yang menumpuk kotak asli >= ini = acuan kelas ('?' / review)
SAME_LABEL_IOU = 0.50                # --dedupe-with-labels: kotak dua gambar dianggap sama
NAME_MAX       = 60                  # panjang maksimum bagian <nama asli> di nama file
PREVIEW_DIR    = "preview_external"
PREVIEW_SIDE   = 1280
DATA_DIRS      = ("finetune_data", "finetune_ext_test")   # dHash dicek silang ke semua folder ini
HOLDOUT_DIR    = "finetune_ext_test"
HOLDOUT_YAML   = """# Dibuat oleh tools/import_external_dataset.py --holdout: UJI EKSTERNAL (tidak pernah dilatih).
# Dievaluasi dengan tools/eval_external.py (lokal) dan sel E notebook. Jangan dipakai untuk melatih.
train: images/test
val: images/test
test: images/test
names:
  0: motorcycle
  1: car
  2: bus
  3: truck
"""
EST_IO_S       = 0.35                # baca + tulis gambar/label/preview per gambar (mini PC)

# Nama file foto stok (watermark, lisensi tidak jelas) dan gambar sintetis
STOCK_PATTERNS = ("istockphoto", "gettyimages", "260nw", "depositphotos", "stock-photo-", "empty_truk_",
                  "shutterstock", "dreamstime", "alamy", "123rf", "adobestock")

# Tabel peta kelas per sumber: (pola nama kelas sumber, target, catatan review).
# Pola memakai nama yang dinormalisasi (huruf kecil, spasi/-/_ -> _) dan glob (* [a-z]); baris
# pertama yang cocok dipakai. Target: kelas aplikasi, "<kelas>?" (+ review), "?" (dari best.onnx), "drop".
PRESETS = {
    "thai_tr1": {
        "judul": "Thai Vehicle Classification Dataset (TR1)",
        "url": "https://github.com/bipulneupane/Thai-Vehicle-Classification-Dataset "
               "(zip lewat link Google Drive di README repo)",
        "lisensi": "Tanpa file lisensi; syarat di README repo: sebutkan dan sitasi artikel di bawah",
        "sitasi": "Neupane, B., Horanont, T., & Aryal, J. (2022). Real-Time Vehicle Classification and "
                  "Tracking Using a Transfer Learning-Improved Deep Learning Network. Sensors, 22(10), 3813. "
                  "https://doi.org/10.3390/s22103813",
        "map": [
            ("car", "car", None),
            ("taxi", "car", None),
            ("bike", "motorcycle?", "bike -> motorcycle: 'bike' Thai TR1 bisa berupa SEPEDA (bukan kelas "
                                    "aplikasi) -> hapus kotak sepeda"),
            ("bus", "bus", None),
            ("pickup", "truck", None),
            ("truck", "truck", None),
            ("trailer", "truck", None),
        ],
        # Penyusun hanya melabel kendaraan yang cukup besar (sisi pendek p5 = 40 px); kendaraan jauh di atas tidak
        # berlabel (best.onnx menambah ~10 kotak kecil per gambar di sana, sering pickup -> car).
        "crop_to_labels": 12,      # potong bagian atas gambar sampai kotak sumber teratas - 12 px
        "mask_small": 32,          # kotak tambahan best.onnx dengan sisi pendek < 32 px ditutup, tidak dilabel
        "name_regex": r"^cam\d+_",
        # Zip TR1 (diperiksa 17-10-2026): 2652 camXX_* (6 kamera), 3627 nama angka = bus saja (dataset bus lain),
        # 3051 f#_frame# = frame CCTV tanpa nama kamera (tidak bisa dipisah train / uji per kamera).
        "name_reason": "nama bukan pola camXX_ (bus dataset lain / frame tanpa nama kamera)",
        "group_regex": r"^(cam\d+)_",
    },
    "pickup_bus": {
        "judul": "Roboflow Universe: bus-hclqm / pick-up",
        "url": "https://universe.roboflow.com/bus-hclqm/pick-up-5fvx2",
        "lisensi": "CC BY 4.0",
        "sitasi": "bus-hclqm. pick-up Dataset. Roboflow Universe. https://universe.roboflow.com/bus-hclqm/"
                  "pick-up-5fvx2 (salin BibTeX dari halaman dataset; cantumkan tanggal akses)",
        "map": [("pick_up", "truck", None), ("pickup", "truck", None)],
    },
    "pickup_overload": {
        "judul": "Roboflow Universe: savingwaternows-workspace / Pickup-Overload-Detection",
        "url": "https://universe.roboflow.com/savingwaternows-workspace/pickup-overload-detection-hvdbt",
        "lisensi": "CC BY 4.0",
        "sitasi": "savingwaternows-workspace. Pickup-Overload-Detection Dataset. Roboflow Universe. "
                  "https://universe.roboflow.com/savingwaternows-workspace/pickup-overload-detection-hvdbt "
                  "(salin BibTeX dari halaman dataset; cantumkan tanggal akses)",
        "map": [
            ("pickup_empty", "truck", None),
            ("pickup_loaded", "truck", None),
            ("pickup_overload", "truck", None),
            ("pickup_overload_detection", "drop", None),     # kelas induk proyek Roboflow, bukan kendaraan
        ],
    },
    "golongan": {
        "judul": "Roboflow Universe: golongan / golongan",
        "url": "https://universe.roboflow.com/golongan/golongan-moa0d",
        "lisensi": "CC BY 4.0",
        "sitasi": "golongan. golongan Dataset. Roboflow Universe. https://universe.roboflow.com/golongan/"
                  "golongan-moa0d (salin BibTeX dari halaman dataset; cantumkan tanggal akses)",
        "map": [
            ("motor", "motorcycle", None),
            ("mobil", "car", None),
            ("bus_kecil", "bus", None),
            ("bus_besar", "bus", None),
            ("pick_up", "truck", None),
            ("pickup", "truck", None),
            ("truk*", "truck", None),
            ("trailer", "truck", None),
            ("mobil_besar", "?", "MOBIL BESAR: kelas diambil dari best.onnx -> tentukan car / bus / truck "
                                 "sesuai konvensi FD_FOCUS"),
            ("lainnya", "?", "LAINNYA: kelas diambil dari best.onnx -> bila bukan motor/mobil/bus/truk "
                             "(sepeda, gerobak, dll.) hapus kotaknya"),
        ],
    },
    "indonesia_vehicles": {
        "judul": "Roboflow Universe: shaffan-madanny / indonesia-vehicles",
        "url": "https://universe.roboflow.com/shaffan-madanny/indonesia-vehicles",
        "lisensi": "CC BY 4.0",
        "sitasi": "shaffan-madanny. indonesia-vehicles Dataset. Roboflow Universe. "
                  "https://universe.roboflow.com/shaffan-madanny/indonesia-vehicles "
                  "(salin BibTeX dari halaman dataset; cantumkan tanggal akses)",
        "map": [
            ("1_*", "motorcycle", None),
            ("2_*", "car", None),
            ("3_*", "car", None),
            ("4_*", "truck?", "4_pick_up_truk_kecil tercampur blind van: van tertutup tanpa bak = car, "
                              "pickup / truk kecil = truck"),
            ("5a*", "bus", None),
            ("5b*", "bus", None),
            ("6[a-z]*", "truck", None),
            ("7[a-z]*", "truck", None),
            ("8_*", "drop", None),
        ],
    },
}

SKIP_REASONS = {
    "pola_nama":    "nama bukan pola preset",
    "stok":         "nama stok / sintetis",
    "augmentasi":   "salinan augmentasi Roboflow (.rf.) lain dari gambar yang sama",
    "tanpa_label":  "tidak ada file label",
    "label_rusak":  "label rusak",
    "tanpa_kotak":  "tidak ada kotak kendaraan setelah peta kelas",
    "only_with":    "tidak berisi kelas --only-with",
    "grup":         "kamera / prefiks di luar --groups atau di --exclude-groups",
    "gagal_baca":   "gambar tidak bisa dibaca",
    "exif":         "orientasi EXIF != 1 (kotak bisa tidak cocok dengan piksel)",
    "kecil":        "sisi terpanjang < --min-side",
    "sudah":        "sudah diimpor sebelumnya",
    "mirip_ft":     "mirip gambar di finetune_data (dHash)",
    "mirip_sumber": "mirip gambar lain dari sumber ini (dHash)",
    "max":          "tidak terpilih --max (sampling berjarak)",
    "kelas_model":  "kotak '?' tidak tertangkap best.onnx (kelas tidak bisa ditentukan)",
    "kotak_kecil":  "semua kotak < 2 px setelah dikonversi",
}

REVIEW_FIELDS = ["prioritas", "gambar", "sumber", "file_asli", "split_asal", "sha1_asli", "lebar", "tinggi",
                 "potong_atas_px", "n_kotak_asli", "n_kotak_ditambah", "n_kotak_ditutup", "n_kotak_dibuang",
                 "kelas_label", "alasan_review", "diimpor"]
SOURCE_FIELDS = ["sumber", "preset", "judul", "url", "lisensi", "sitasi", "folder_asal", "perintah",
                 "impor_terakhir", "n_gambar"]
FILTER_FIELDS = ["file_asli", "split_asal", "keputusan", "alasan", "detail", "gambar"]
BOX_FIELDS    = ["gambar", "i", "kelas", "kelas_sumber", "asal", "conf", "x1", "y1", "x2", "y2"]

ADDED_COLOR = pfd.CAND_COLOR      # oranye: kotak yang ditambah best.onnx
GONE_COLOR  = pfd.GONE_COLOR      # abu-abu: kotak sumber yang dibuang
FLAG_COLOR  = pfd.NEST_COLOR      # kuning: kotak yang wajib diperiksa


# ══════════════════════════════════════════════════════════════
# NAMA KELAS & PETA KELAS
# ══════════════════════════════════════════════════════════════

def norm(name: str) -> str:
    """Nama kelas dinormalisasi: huruf kecil, spasi / '-' / '_' berurutan -> satu '_'."""
    return re.sub(r"[\s_\-]+", "_", str(name).strip().lower()).strip("_")


def norm_pattern(pat: str) -> str:
    """Seperti norm(), tetapi isi [...] (kelas karakter glob, mis. 6[a-z]*) tidak diubah."""
    parts = re.split(r"(\[[^\]]*\])", pat.strip().lower())
    return "".join(p if p.startswith("[") else re.sub(r"[\s_\-]+", "_", p) for p in parts).strip("_")


def parse_target(value: str, where: str) -> dict:
    v = value.strip().lower()
    if v == "drop":
        return {"kind": "drop", "cls": None, "review": False}
    if v == "?":
        return {"kind": "model", "cls": None, "review": True}
    review = v.endswith("?")
    v = v[:-1].strip() if review else v
    if v.isdigit() and int(v) < len(CLASSES):
        cls = int(v)
    elif v in CLS_ID:
        cls = CLS_ID[v]
    else:
        raise SystemExit(f"[PETA] {where}: target {value!r} tidak dikenal. Pakai {' / '.join(CLASSES)}, "
                         f"'<kelas>?' (dipetakan + wajib review), '?' (kelas dari best.onnx) atau 'drop'.")
    return {"kind": "cls", "cls": cls, "review": review}


def build_rules(preset: Optional[dict], maps: List[str]) -> List[dict]:
    """--map lebih dulu (menimpa preset), lalu tabel preset. Baris pertama yang cocok dipakai."""
    rules = []
    for m in maps:
        for part in m.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise SystemExit(f"[PETA] --map {part.strip()!r}: format harus nama=kelas")
            name, value = part.rsplit("=", 1)
            rules.append({"pattern": norm_pattern(name), "note": None, "dari": "--map",
                          **parse_target(value, f"--map {part.strip()}")})
    for pat, value, note in (preset or {}).get("map", []):
        rules.append({"pattern": norm_pattern(pat), "note": note, "dari": "preset", **parse_target(value, "preset")})
    return rules


def resolve_classes(names: List[str], rules: List[dict]) -> Tuple[Dict[int, dict], List[int]]:
    cmap, unknown = {}, []
    for i, n in enumerate(names):
        rule = next((r for r in rules if fnmatch.fnmatchcase(norm(n), r["pattern"])), None)
        if rule is None:
            unknown.append(i)
            continue
        note = rule["note"]
        if note is None and rule["kind"] == "model":
            note = f"'{n}': kelas diambil dari best.onnx -> periksa kelasnya"
        elif note is None and rule["review"]:
            note = f"'{n}' -> {CLASSES[rule['cls']]}: periksa kelasnya"
        cmap[i] = {"name": n, "kind": rule["kind"], "cls": rule["cls"], "review": rule["review"],
                   "note": note, "pattern": rule["pattern"], "dari": rule["dari"]}
    return cmap, unknown


def target_txt(c: dict) -> str:
    if c["kind"] == "drop":
        return "DIBUANG"
    if c["kind"] == "model":
        return "? (kelas dari best.onnx, review)"
    return CLASSES[c["cls"]] + (" (review)" if c["review"] else "")


def find_root(src: Path) -> Path:
    """Zip Roboflow kadang diekstrak ke subfolder: pakai folder data.yaml bila hanya ada satu."""
    if (src / "data.yaml").exists() or (src / "data.yml").exists():
        return src
    found = sorted({p.parent for pat in ("data.yaml", "data.yml") for p in src.glob(f"*/{pat}")} |
                   {p.parent for pat in ("data.yaml", "data.yml") for p in src.glob(f"*/*/{pat}")})
    if len(found) == 1:
        print(f"[SUMBER] data.yaml ada di {found[0]}: folder itu yang dipakai.")
        return found[0]
    if len(found) > 1:
        raise SystemExit("[SUMBER] Lebih dari satu data.yaml di bawah folder ini; tunjuk satu folder dataset:\n  " +
                         "\n  ".join(str(f) for f in found))
    return src


def find_names(src: Path, classes_arg: Optional[str]) -> Tuple[List[str], str]:
    found, origin = None, None
    yamls = [src / f for f in ("data.yaml", "data.yml") if (src / f).exists()]
    if not yamls:                                  # mis. Thai TR1: traffic.yaml
        others = sorted(p for ext in ("*.yaml", "*.yml") for p in src.glob(ext))
        yamls = others if len(others) == 1 else []
    for p in yamls:
        fname = p.name
        if p.exists():
            import yaml
            d = yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}
            names = d.get("names")
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names, key=lambda k: int(k))]
            if isinstance(names, list) and names:
                found, origin = [str(n) for n in names], fname
            break
    if found is None:
        for fname in ("classes.txt", "obj.names", "_darknet.labels", "labels/classes.txt", "train/_darknet.labels"):
            p = src / fname
            if p.exists():
                lines = [l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
                if lines:
                    found, origin = lines, fname
                    break
    if classes_arg:
        given = [c.strip() for c in classes_arg.split(",") if c.strip()]
        if found is not None and [norm(x) for x in found] != [norm(x) for x in given]:
            print(f"[KELAS] PERINGATAN: --classes {given} berbeda dengan {origin} {found}. "
                  f"--classes yang dipakai: pastikan urutannya sesuai README dataset.")
        return given, "--classes"
    if found is None:
        raise SystemExit("[KELAS] Nama kelas tidak ditemukan (data.yaml / classes.txt / obj.names). Berikan "
                         '--classes "a,b,c" sesuai URUTAN id kelas di README dataset (urutan salah = label salah).')
    return found, origin


# ══════════════════════════════════════════════════════════════
# FILE SUMBER: gambar, label, nama
# ══════════════════════════════════════════════════════════════

def label_for(img: Path) -> Optional[Path]:
    """.../images/x.jpg -> .../labels/x.txt (konvensi YOLO), atau x.txt di folder yang sama (Darknet)."""
    parts = img.parts
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:-1], img.stem + ".txt")
            if cand.exists():
                return cand
            break
    cand = img.with_suffix(".txt")
    return cand if cand.exists() else None


def discover(src: Path) -> List[dict]:
    items = []
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        rel = p.relative_to(src)
        if any(part.startswith(".") or part == "__MACOSX" for part in rel.parts):
            continue
        split = next((SRC_SPLIT[x.lower()] for x in rel.parts[:-1] if x.lower() in SRC_SPLIT), "")
        stem = original_stem(p)
        items.append({"path": p, "rel": str(rel), "label": label_for(p), "split_asal": split,
                      "stem": stem, "clean": clean_name(stem), "rf": ".rf." in p.stem, "skip": None})
    return items


def original_stem(p: Path) -> str:
    """Roboflow: 'cam01_0001_jpg.rf.<hash>.jpg' -> 'cam01_0001'."""
    stem = p.stem.split(".rf.")[0]
    return re.sub(r"_(jpe?g|png|bmp|webp|tiff?)$", "", stem, flags=re.IGNORECASE)


def clean_name(stem: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", stem.lower())
    s = re.sub(r"_+", "_", s).strip("_-")
    if len(s) > NAME_MAX:
        s = s[:NAME_MAX].rstrip("_-") + "_" + hashlib.sha1(stem.encode("utf-8")).hexdigest()[:6]
    return s or "img"


def parse_src_label(path: Path, n_names: int):
    """
    Label YOLO sumber -> ([(id kelas, [x1, y1, x2, y2] ternormalisasi)], error, id di luar daftar, n poligon).
    Baris poligon (export segmentasi) diubah menjadi kotak pembungkusnya.
    """
    boxes, errors, bad_ids, n_poly = [], [], [], 0
    for n, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            errors.append(f"baris {n} bukan angka")
            continue
        if vals[0] < 0 or vals[0] != int(vals[0]):
            errors.append(f"baris {n}: id kelas {parts[0]!r}")
            continue
        c, coords = int(vals[0]), vals[1:]
        if c >= n_names:
            bad_ids.append(c)
            continue
        if len(coords) == 4:
            cx, cy, w, h = coords
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[0::2], coords[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            n_poly += 1
        else:
            errors.append(f"baris {n}: {len(parts)} kolom")
            continue
        if min(x1, y1) < -0.05 or max(x2, y2) > 1.05:
            errors.append(f"baris {n}: koordinat tidak ternormalisasi")
            continue
        x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in (x1, y1, x2, y2))
        if x2 > x1 and y2 > y1:
            boxes.append((c, [x1, y1, x2, y2]))
    return boxes, errors, bad_ids, n_poly


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def group_key(clean: str, preset: Optional[dict]) -> str:
    """Kamera (preset, mis. cam01) atau prefiks nama sebelum deretan >= 3 angka (IMG_2034 -> img)."""
    rx = (preset or {}).get("group_regex")
    if rx:
        m = re.match(rx, clean)
        if m:
            return m.group(1)
    m = re.match(r"^(.*?)\d{3,}", clean)
    return (m.group(1).rstrip("_-") if m else clean) or "-"


def exif_orientation(data: bytes) -> int:
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return int(im.getexif().get(0x0112, 1) or 1)
    except Exception:
        return 1


# ══════════════════════════════════════════════════════════════
# dHash (sama dengan sel 4 notebook: 8x8, Hamming)
# ══════════════════════════════════════════════════════════════

def dhash(gray) -> int:
    im = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (im[:, 1:] > im[:, :-1]).flatten()), 2)


def hamming(arr: np.ndarray, h: int) -> np.ndarray:
    x = np.bitwise_xor(arr, np.uint64(h))
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1)


class HashIndex:
    def __init__(self):
        self.arr, self.n, self.refs = np.zeros(256, np.uint64), 0, []

    def add(self, h: int, ref) -> None:
        if self.n == len(self.arr):
            self.arr = np.concatenate([self.arr, np.zeros_like(self.arr)])
        self.arr[self.n] = np.uint64(h)
        self.n += 1
        self.refs.append(ref)

    def near(self, h: int, thr: int) -> List[Tuple[int, object]]:
        if not self.n or thr < 0:
            return []
        d = hamming(self.arr[:self.n], h)
        return sorted(((int(d[i]), self.refs[i]) for i in np.nonzero(d <= thr)[0]), key=lambda t: t[0])


def read_gray(path: Path):
    data = path.read_bytes()
    return data, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def same_labels(a: List[tuple], b: List[tuple]) -> bool:
    if len(a) != len(b):
        return False
    used = set()
    for c, bx in a:
        j = next((j for j, (c2, b2) in enumerate(b) if j not in used and c2 == c and iou(bx, b2) >= SAME_LABEL_IOU),
                 None)
        if j is None:
            return False
        used.add(j)
    return True


# ══════════════════════════════════════════════════════════════
# SAMPLING BERJARAK
# ══════════════════════════════════════════════════════════════

def spaced(seq: list, n: int) -> list:
    """n item diambil merata dari awal sampai akhir (sama dengan limit_frames extract)."""
    if n >= len(seq):
        return list(seq)
    if n <= 0:
        return []
    if n == 1:
        return [seq[len(seq) // 2]]
    return [seq[i] for i in sorted({round(i * (len(seq) - 1) / (n - 1)) for i in range(n)})]


def sample_groups(groups: Dict[str, list], n: int) -> list:
    """
    Kuota per kamera / prefiks sebanding ukurannya, minimal 1 per grup bila n >= jumlah grup,
    lalu diambil berjarak di dalam grup (urutan nama ~ urutan waktu).
    """
    total = sum(len(v) for v in groups.values())
    keys = sorted(groups, key=natural_key)
    if total <= n:
        return [it for k in keys for it in groups[k]]
    if n < len(keys):
        return spaced([it for k in keys for it in groups[k]], n)
    rest, spare = n - len(keys), total - len(keys)
    share = {k: rest * (len(groups[k]) - 1) / spare for k in keys}
    quota = {k: 1 + int(share[k]) for k in keys}
    left = n - sum(quota.values())
    for k in sorted(keys, key=lambda k: -(share[k] - int(share[k])))[:left]:
        quota[k] += 1
    return [it for k in keys for it in spaced(groups[k], quota[k])]


# ══════════════════════════════════════════════════════════════
# LENGKAPI LABEL (best.onnx)
# ══════════════════════════════════════════════════════════════

def complete_labels(it: dict, dets: Optional[List[dict]], W: int, H: int) -> dict:
    """
    Kotak sumber (sudah dipetakan) + deteksi best.onnx -> label akhir + alasan review.
    dets None (--holdout): tanpa model sama sekali; label = kotak sumber saja.
    Return {"boxes": [...], "reasons": [(prioritas, teks)], "n_dup": .., "dropped": [...], "skip": kunci|None}.
    """
    use_model = dets is not None
    dets = dets or []
    kept, dropped, n_dup = [], [], 0
    for b in it["boxes"]:
        nb = b["nbox"]
        bb = dict(b, box=[nb[0] * W, nb[1] * H, nb[2] * W, nb[3] * H], src="asli", conf=None)
        if b["kind"] == "drop":
            dropped.append(bb)
        elif b["kind"] == "cls" and any(k["kind"] == "cls" and k["cls"] == b["cls"] and
                                        iou(k["box"], bb["box"]) > DUP_SAME_IOU for k in kept):
            n_dup += 1                                       # kotak asli ganda sekelas
        else:
            kept.append(bb)

    dets, _ = pfd.dedupe(dets)                               # kelas ganda di satu kendaraan: conf tertinggi
    reasons: Dict[Tuple[int, str], List[str]] = {}

    def note(prio: int, text: str, extra: str = "") -> None:
        reasons.setdefault((prio, text), []).append(extra)

    unresolved = []
    for b in kept:
        best = max(dets, key=lambda d: iou(d["box"], b["box"]), default=None)
        ov = iou(best["box"], b["box"]) if best else 0.0
        seen = f"{CLASSES[best['cls']]} {best['conf']:.2f}" if ov >= MODEL_CLS_IOU else "tidak terdeteksi"
        if b["kind"] == "model":
            if ov >= MODEL_CLS_IOU:
                b["cls"] = best["cls"]
                note(1, b["note"], f"-> {seen}")
            else:
                unresolved.append(b)
        elif b["review"]:
            note(1, b["note"], seen if use_model else "")
        elif ov >= MODEL_CLS_IOU and best["cls"] != b["cls"]:
            note(2, f"kotak {CLASSES[b['cls']]} ('{b['src_name']}') dilihat best.onnx sebagai kelas lain: pastikan "
                    f"kelasnya sesuai konvensi FD_FOCUS (mis. pickup double-cab)", seen)
    if unresolved:
        return {"skip": "kelas_model",
                "detail": ", ".join(sorted({b["src_name"] for b in unresolved})) +
                          (" tanpa deteksi best.onnx" if use_model else " (--holdout tidak memakai model)")}

    existing = [b["box"] for b in kept] + [b["box"] for b in dropped]
    added = []
    for d in dets:
        if all(iou(d["box"], e) < ADD_MAX_IOU for e in existing):
            added.append(dict(d, src="model", src_name="best.onnx"))
        elif any(iou(d["box"], g["box"]) >= ADD_MAX_IOU for g in dropped) and \
                all(iou(d["box"], k["box"]) < ADD_MAX_IOU for k in kept):
            g = max(dropped, key=lambda g: iou(d["box"], g["box"]))
            note(2, f"best.onnx melihat kendaraan pada kotak '{g['src_name']}' yang dibuang (kelas bukan aplikasi): "
                    f"tambahkan bila memang kendaraan", f"{CLASSES[d['cls']]} {d['conf']:.2f}")
    if added:
        per = {}
        for d in added:
            per[CLASSES[d["cls"]]] = per.get(CLASSES[d["cls"]], 0) + 1
        note(2, f"{len(added)} kotak ditambah best.onnx ({', '.join(f'{k} {v}' for k, v in per.items())}): hapus yang "
                f"salah, rapatkan yang longgar, tambahkan kendaraan yang masih terlewat")

    final = kept + added
    for i in range(len(final)):
        for j in range(i + 1, len(final)):
            a, b = final[i], final[j]
            v, m = iou(a["box"], b["box"]), iom(a["box"], b["box"])
            pair = f"{CLASSES[a['cls']]} & {CLASSES[b['cls']]}"
            if v >= pfd.CHECK_DUP_IOU:
                note(1, "kotak ganda? (dua kotak di satu kendaraan) -> sisakan satu dengan kelas yang benar",
                     f"{pair} IoU {v:.2f}")
            elif m >= pfd.NEST_IOM and (a["cls"] == b["cls"] or (a["cls"] in FOUR_WHEEL and b["cls"] in FOUR_WHEEL)):
                small = a if area(a["box"]) < area(b["box"]) else b
                small["flag"] = True
                note(1, "kotak bersarang: potongan kendaraan yang sama -> hapus kotak kecil; kendaraan lain di "
                        "belakang -> biarkan", f"{pair} IoM {m:.2f}")
    for b in final:
        if b["box"][2] - b["box"][0] < pfd.CHECK_MIN_PX or b["box"][3] - b["box"][1] < pfd.CHECK_MIN_PX:
            b["flag"] = True
            note(1, "kotak sangat kecil (< 4 px): salah klik di sumber? hapus atau perbaiki")
        if b["src"] == "asli" and (b["review"] or b["kind"] == "model"):
            b["flag"] = True
    if n_dup:
        note(3, f"{n_dup} kotak asli ganda (kelas sama, IoU > {DUP_SAME_IOU:.1f}) dibuang")
    if dropped:
        note(3, f"{len(dropped)} kotak sumber dibuang (kelas bukan aplikasi: "
                f"{', '.join(sorted({g['src_name'] for g in dropped}))})")

    out = []
    for (prio, text), extras in sorted(reasons.items(), key=lambda kv: kv[0][0]):
        extras = [e for e in extras if e]
        if extras:
            uniq = sorted(set(extras))
            text += f" [{len(extras)}x: " + "; ".join(uniq[:4]) + (" ..." if len(uniq) > 4 else "") + "]"
        out.append((prio, text))
    return {"boxes": final, "reasons": out, "n_dup": n_dup, "dropped": dropped, "skip": None}


def crop_top(it: dict, img, pad: int):
    """
    Potong bagian atas gambar sampai kotak sumber teratas - pad: kendaraan jauh yang tidak dilabel penyusun
    dataset ikut terbuang. Return (gambar, y0, item dengan kotak ternormalisasi terhadap gambar baru).
    """
    H = img.shape[0]
    tops = [b["nbox"][1] for b in it["boxes"] if b["kind"] != "drop"]
    y0 = max(0, int(min(tops) * H) - pad) if tops else 0
    if y0 <= 0:
        return img, 0, it
    Hn = H - y0
    boxes = []
    for b in it["boxes"]:
        x1, y1, x2, y2 = b["nbox"]
        y1n, y2n = max(0.0, (y1 * H - y0) / Hn), min(1.0, (y2 * H - y0) / Hn)
        if y2n > y1n:
            boxes.append(dict(b, nbox=[x1, y1n, x2, y2n]))
    return img[y0:], y0, dict(it, boxes=boxes)


def mask_small(img, res: dict, px: int) -> List[list]:
    """
    Kotak tambahan best.onnx yang sisi pendeknya < px (kendaraan kecil yang tidak dilabel sumber; kelasnya sering
    tidak bisa dipastikan) ditutup warna latar sekitarnya dan TIDAK dilabel. Kotak yang menumpuk kotak lain tidak
    ditutup (supaya kendaraan berlabel tidak rusak). Return daftar kotak yang ditutup.
    """
    H, W = img.shape[:2]
    keep, masked = [], []
    for b in res["boxes"]:
        x1, y1, x2, y2 = b["box"]
        small = b["src"] == "model" and min(x2 - x1, y2 - y1) < px
        if small and all(iom(b["box"], o["box"]) < 0.05 for o in res["boxes"] if o is not b):
            masked.append(b)
        else:
            keep.append(b)
    for b in masked:
        x1, y1, x2, y2 = pfd.clip_box([b["box"][0] - 2, b["box"][1] - 2, b["box"][2] + 2, b["box"][3] + 2], W, H)
        X1, Y1, X2, Y2 = max(0, x1 - 6), max(0, y1 - 6), min(W, x2 + 6), min(H, y2 + 6)
        ring = np.concatenate([img[Y1:y1, X1:X2].reshape(-1, 3), img[y2:Y2, X1:X2].reshape(-1, 3),
                               img[y1:y2, X1:x1].reshape(-1, 3), img[y1:y2, x2:X2].reshape(-1, 3)])
        img[y1:y2, x1:x2] = np.median(ring, axis=0) if len(ring) else img[y1:y2, x1:x2].mean(axis=(0, 1))
    res["boxes"] = keep
    return [b["box"] for b in masked]


def replace_rows(path: Path, fields: List[str], image: str, rows: List[dict]) -> None:
    """Baris lama milik `image` diganti `rows`; baris gambar lain dipertahankan."""
    old = [r for r in pfd.read_csv(path) if r.get("gambar") != image]
    pfd.write_csv(path, fields, sorted(old + rows, key=lambda r: (natural_key(r["gambar"]), int(r["i"]))), excel=True)


def draw_preview(img, name: str, res: dict, prio: int):
    vis = img.copy()
    for g in res["dropped"]:
        x1, y1, x2, y2 = map(int, g["box"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), GONE_COLOR, 1)
        pfd._text(vis, f"dibuang: {g['src_name']}", (x1, y2 + 13), GONE_COLOR, 0.42)
    for m in res.get("masked", []):
        x1, y1, x2, y2 = map(int, m)
        cv2.rectangle(vis, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (90, 90, 90), 1)
    for b in res["boxes"]:
        col = pfd.CLS_COLOR[b["cls"]]
        if b["src"] == "model":
            pfd._dashed_rect(vis, b["box"], ADDED_COLOR, 2)
            pfd._text(vis, f"+ {CLASSES[b['cls']]} {b['conf']:.2f}", (b["box"][0], b["box"][1] - 4), ADDED_COLOR)
        else:
            x1, y1, x2, y2 = map(int, b["box"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            pfd._text(vis, f"{CLASSES[b['cls']]} ({b['src_name']})", (x1, y1 - 4), col)
        if b.get("flag"):
            x1, y1, x2, y2 = map(int, b["box"])
            cv2.rectangle(vis, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), FLAG_COLOR, 1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], pfd.HEADER_H), (0, 0, 0), -1)
    pfd._text(vis, f"{name}  P{prio}", (8, 18), (255, 255, 255), 0.5, min_y=0)
    pfd._text(vis, "tebal = kotak sumber | oranye putus-putus = DITAMBAH best.onnx | kuning = periksa | "
                   "abu = dibuang", (8, 38), (200, 200, 200), 0.42, min_y=0)
    s = PREVIEW_SIDE / max(vis.shape[:2])
    if s < 1:
        vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return vis


class DeferInterrupt:
    """Ctrl+C di tengah penulisan satu gambar ditunda sampai gambar + label + baris CSV selesai."""

    def __enter__(self):
        self.hit = False
        try:
            self.old = signal.signal(signal.SIGINT, self._handler)
        except ValueError:                       # bukan thread utama
            self.old = None
        return self

    def _handler(self, *_):
        self.hit = True

    def __exit__(self, *exc):
        if self.old is not None:
            signal.signal(signal.SIGINT, self.old)
        if self.hit:
            raise KeyboardInterrupt
        return False


# ══════════════════════════════════════════════════════════════
# CSV
# ══════════════════════════════════════════════════════════════

def upsert_csv(path: Path, fields: List[str], key: str, rows: List[dict], sort) -> None:
    new = {r[key]: r for r in rows}
    old = [r for r in pfd.read_csv(path) if r.get(key) not in new]
    pfd.write_csv(path, fields, sorted(old + list(new.values()), key=sort), excel=True)


def review_sort(r: dict):
    return (int(r.get("prioritas") or 9), r.get("sumber", ""), natural_key(r.get("gambar", "")))


# ══════════════════════════════════════════════════════════════
# UTAMA
# ══════════════════════════════════════════════════════════════

def run(args) -> int:
    if args.split != "train":
        raise SystemExit(f"[SPLIT] Data publik hanya boleh masuk split train (diminta: {args.split}). val / test "
                         f"tetap frame input1-4 supaya kriteria B / C tidak berubah. Uji eksternal: --holdout.")
    if not args.src:
        raise SystemExit("[SUMBER] Folder dataset belum diberikan (lihat --help).")
    preset = PRESETS.get(args.preset) if args.preset else None
    source = re.sub(r"[^a-z0-9_]+", "_", (args.source_name or args.preset or "").lower()).strip("_")
    if not source:
        raise SystemExit("[SUMBER] Tanpa --preset, --source-name wajib diisi (dipakai di nama file ext_<sumber>_...).")
    holdout = args.holdout
    out = Path(args.holdout_out or ROOT / HOLDOUT_DIR).resolve() if holdout else Path(args.out).resolve()
    split_dir = "test" if holdout else "train"
    src = find_root(pfd._resolve(args.src).resolve())
    if not src.is_dir():
        raise SystemExit(f"[SUMBER] Folder tidak ada: {src}")
    if not holdout and not (out / "manifest.csv").exists():
        raise SystemExit(f"[OUT] {out / 'manifest.csv'} tidak ada: jalankan 'prepare_finetune_dataset.py extract' "
                         f"dulu (check / pack membutuhkan folder hasil extract).")
    if holdout and (out / "manifest.csv").exists():
        raise SystemExit(f"[OUT] {out} berisi manifest.csv (folder extract): uji eksternal harus di folder sendiri.")
    if out == src or out in src.parents or src in out.parents:
        raise SystemExit(f"[SUMBER] Folder sumber dan folder hasil saling bertumpuk: {src} / {out}")
    img_dir, lbl_dir, review_dir = out / "images" / split_dir, out / "labels" / split_dir, out / "review"
    data_roots = [out] + [r for r in (ROOT / d for d in DATA_DIRS) if r.resolve() != out and (r / "images").is_dir()]
    review_csv = review_dir / "external_review.csv"
    meta = {"judul": (preset or {}).get("judul", source), "url": args.url or (preset or {}).get("url", ""),
            "lisensi": args.license or (preset or {}).get("lisensi", ""),
            "sitasi": args.citation or (preset or {}).get("sitasi", "")}
    for k in ("url", "lisensi", "sitasi"):
        if not meta[k]:
            print(f"[SUMBER] PERINGATAN: {k} sumber '{source}' kosong (isi --url / --license / --citation untuk tesis).")
            meta[k] = "BELUM DIISI"

    # ── Nama kelas + peta kelas ──
    names, names_from = find_names(src, args.classes)
    rules = build_rules(preset, args.map)
    cmap, unknown = resolve_classes(names, rules)
    items = discover(src)
    print(f"[SUMBER] {src}\n         {len(items)} gambar, {len(names)} kelas dari {names_from}; sumber = '{source}'"
          f"{'' if preset else ' (tanpa preset)'}")
    if not items:
        raise SystemExit("[SUMBER] Tidak ada gambar (.jpg/.png/...) di folder ini.")

    # Semua label dibaca dulu (murah): kelas tak dikenal / id di luar daftar = berhenti sebelum menulis apa pun
    used = [0] * len(names)
    bad_ids: Dict[int, int] = {}
    for it in items:
        if it["label"] is None:
            continue
        boxes, errors, bad, n_poly = parse_src_label(it["label"], len(names))
        it.update({"src_boxes": boxes, "label_errors": errors, "n_poly": n_poly})
        for c, _ in boxes:
            used[c] += 1
        for c in bad:
            bad_ids[c] = bad_ids.get(c, 0) + 1
    if bad_ids:
        raise SystemExit(f"[KELAS] Label memakai id kelas {sorted(bad_ids)} padahal hanya ada {len(names)} nama "
                         f"kelas ({names_from}: {names}). --classes kurang / salah urutan?")
    unknown_used = [i for i in unknown if used[i]]
    print("[PETA KELAS] (nama sumber -> kelas aplikasi, jumlah kotak di semua label)")
    for i, n in enumerate(names):
        tgt = target_txt(cmap[i]) if i in cmap else "TIDAK DIKENAL"
        print(f"         {i:>2} {n!r:<28} -> {tgt:<34} {used[i]:>6} kotak")
    if unknown_used:
        raise SystemExit("[PETA] Kelas sumber tanpa aturan peta (tidak ditebak): " +
                         ", ".join(repr(names[i]) for i in unknown_used) +
                         '.\n       Tambahkan --map "nama=kelas" (motorcycle / car / bus / truck, "<kelas>?" '
                         'untuk review, "?" = kelas dari best.onnx, drop = buang kotak).')
    for i in unknown:
        print(f"[PETA] Catatan: kelas {names[i]!r} tidak dikenal tetapi tidak dipakai di label mana pun (diabaikan).")
    only = None
    if args.only_with:
        only = {norm_pattern(p) for p in args.only_with}
        for p in only:
            if not any(fnmatch.fnmatchcase(norm(n), p) for n in names):
                raise SystemExit(f"[FILTER] --only-with {p!r} tidak cocok dengan kelas sumber mana pun: {names}")

    # ── Filter murah (tanpa membaca gambar) ──
    skip_pats = tuple(s.lower() for s in STOCK_PATTERNS + tuple(args.skip_pattern))
    name_rx = re.compile(preset["name_regex"], re.IGNORECASE) if preset and preset.get("name_regex") else None
    for it in items:
        low = it["path"].name.lower()
        if name_rx and not name_rx.search(it["stem"]):
            it["skip"], it["detail"] = "pola_nama", ""
        elif any(p in low for p in skip_pats):
            it["skip"], it["detail"] = "stok", next(p for p in skip_pats if p in low)
    rf_groups: Dict[str, List[dict]] = {}
    for it in items:
        if it["skip"] is None and it["rf"]:
            rf_groups.setdefault(it["stem"].lower(), []).append(it)
    n_rf_multi = 0
    for group in rf_groups.values():
        if len(group) > 1:
            n_rf_multi += 1
            # valid / test Roboflow tidak pernah diaugmentasi: utamakan salinan dari sana
            group.sort(key=lambda it: (it["split_asal"] == "train", natural_key(it["rel"])))
            for it in group[1:]:
                it["skip"], it["detail"] = "augmentasi", f"salinan dari {group[0]['rel']}"
    for it in items:
        if it["skip"]:
            continue
        if it["label"] is None:
            it["skip"], it["detail"] = "tanpa_label", ""
            continue
        if it["label_errors"]:
            it["skip"], it["detail"] = "label_rusak", "; ".join(it["label_errors"][:3])
            continue
        boxes = []
        for c, nb in it["src_boxes"]:
            m = cmap[c]
            boxes.append({"src_name": m["name"], "kind": m["kind"], "cls": m["cls"], "review": m["review"],
                          "note": m["note"], "nbox": nb})
        it["boxes"] = boxes
        if not any(b["kind"] != "drop" for b in boxes):
            it["skip"], it["detail"] = "tanpa_kotak", f"{len(boxes)} kotak, semuanya dibuang" if boxes else "label kosong"
        elif only and not any(fnmatch.fnmatchcase(norm(b["src_name"]), p) for b in boxes for p in only):
            it["skip"], it["detail"] = "only_with", ""
    groups_in = {g.strip().lower() for g in ",".join(args.groups or []).split(",") if g.strip()}
    groups_out = {g.strip().lower() for g in ",".join(args.exclude_groups or []).split(",") if g.strip()}
    for it in items:
        it["group"] = group_key(it["clean"], preset)
        if it["skip"] is None and ((groups_in and it["group"] not in groups_in) or it["group"] in groups_out):
            it["skip"], it["detail"] = "grup", it["group"]
    if args.dry_run and (args.list_groups or groups_in or groups_out):
        stat: Dict[str, Dict[str, int]] = {}
        for it in items:
            if it["skip"] in (None, "grup") and it.get("boxes"):
                s = stat.setdefault(it["group"], {"gambar": 0})
                s["gambar"] += 1
                for b in it["boxes"]:
                    s[b["src_name"]] = s.get(b["src_name"], 0) + 1
        print(f"[GRUP] {len(stat)} kamera / prefiks (sebelum filter gambar, dHash, --max):")
        for g, s in sorted(stat.items(), key=lambda kv: natural_key(kv[0])):
            tag = " (dipilih)" if groups_in and g in groups_in else " (dikecualikan)" if g in groups_out else ""
            print(f"         {g:<14} {s.pop('gambar'):>6} gambar | " +
                  ", ".join(f"{k} {v}" for k, v in sorted(s.items())) + tag)

    # ── Baca gambar: ukuran, EXIF, dHash, sha1 ──
    prev_rows = pfd.read_csv(review_csv)
    mine = {r["gambar"]: r for r in prev_rows if r.get("sumber") == source}
    done_sha = {r["sha1_asli"]: r["gambar"] for r in mine.values() if r.get("sha1_asli")}
    todo_read = [it for it in items if it["skip"] is None]
    print(f"[FILTER] Membaca {len(todo_read)} gambar (ukuran, EXIF, dHash) ...")
    t0 = time.perf_counter()
    for k, it in enumerate(todo_read, 1):
        data, gray = read_gray(it["path"])
        it["sha1"] = hashlib.sha1(data).hexdigest()
        if gray is None:
            it["skip"], it["detail"] = "gagal_baca", ""
            continue
        it["H"], it["W"] = gray.shape[:2]
        it["hash"] = dhash(gray)
        orient = exif_orientation(data)
        if it["sha1"] in done_sha:
            it["skip"], it["detail"], it["name"] = "sudah", done_sha[it["sha1"]], done_sha[it["sha1"]]
        elif orient != 1:
            it["skip"], it["detail"] = "exif", f"orientasi {orient}"
        elif max(it["W"], it["H"]) < args.min_side:
            it["skip"], it["detail"] = "kecil", f"{it['W']}x{it['H']}"
        if k % 500 == 0:
            print(f"         {k}/{len(todo_read)} ({time.perf_counter() - t0:.0f} s)")

    # ── Near-duplicate: terhadap finetune_data + finetune_ext_test (semua split; impor sumber ini di folder
    #    tujuan tidak ikut, itu ditangani sha1 / dedupe di dalam sumber) ──
    existing = HashIndex()
    for root in data_roots:
        for sub in sorted(p for p in (root / "images").iterdir() if p.is_dir()) if (root / "images").is_dir() else []:
            for p in sorted(sub.glob("*.jpg")):
                if root == out and p.stem in mine:
                    continue
                _, gray = read_gray(p)
                if gray is not None:
                    existing.add(dhash(gray), f"{root.name}/{sub.name}/{p.name}")
    for it in items:
        if it["skip"] is None:
            near = existing.near(it["hash"], args.dhash_max)
            if near:
                it["skip"], it["detail"] = "mirip_ft", f"{near[0][1]} (Hamming {near[0][0]})"

    # ── Near-duplicate di dalam sumber: yang sudah diimpor dulu, lalu urut kamera / nama ──
    pool = sorted([it for it in items if it["skip"] in (None, "sudah") and "hash" in it],
                  key=lambda it: (it["skip"] != "sudah", natural_key(it["group"]), natural_key(it["clean"])))
    kept_idx = HashIndex()
    lost_by_group: Dict[str, List[int]] = {}
    for it in pool:
        lbl = [(b["cls"] if b["kind"] == "cls" else -1, b["nbox"]) for b in it.get("boxes", []) if b["kind"] != "drop"]
        near = kept_idx.near(it["hash"], args.dhash_max)
        if args.dedupe_with_labels:
            near = [(d, o) for d, o in near if same_labels(lbl, o["lbl"])]
        g = lost_by_group.setdefault(it["group"], [0, 0])
        g[0] += 1
        if near and it["skip"] is None:
            it["skip"], it["detail"] = "mirip_sumber", f"{near[0][1]['it']['rel']} (Hamming {near[0][0]})"
            g[1] += 1
            continue
        kept_idx.add(it["hash"], {"it": it, "lbl": lbl})

    # ── --max: total gambar sumber ini (yang sudah diimpor ikut dihitung) ──
    cands = [it for it in items if it["skip"] is None]
    n_prev = len(mine)
    if args.max:
        quota = max(0, args.max - n_prev)
        groups: Dict[str, List[dict]] = {}
        for it in sorted(cands, key=lambda it: natural_key(it["clean"])):
            groups.setdefault(it["group"], []).append(it)
        chosen = {id(it) for it in sample_groups(groups, quota)}
        for it in cands:
            if id(it) not in chosen:
                it["skip"], it["detail"] = "max", f"kuota {quota} (= --max {args.max} - {n_prev} sudah diimpor)"
        cands = [it for it in cands if id(it) in chosen]

    # ── Nama hasil (tidak menimpa apa pun; unik tanpa beda huruf besar/kecil) ──
    taken = {p.stem.lower() for split in SPLITS for p in (out / "images" / split).glob("*")}
    taken |= {p.stem.lower() for p in lbl_dir.glob("*.txt")}
    taken |= {g.lower() for g in mine}
    for it in sorted(cands, key=lambda it: natural_key(it["rel"])):
        base = f"ext_{source}_{it['clean']}"
        name, k = base, 2
        while name.lower() in taken:
            name, k = f"{base}_{k}", k + 1
        taken.add(name.lower())
        it["name"] = name

    # ── Ringkasan ──
    reason_txt = dict(SKIP_REASONS, pola_nama=(preset or {}).get("name_reason", SKIP_REASONS["pola_nama"]))
    counts: Dict[str, int] = {}
    for it in items:
        if it["skip"]:
            counts[it["skip"]] = counts.get(it["skip"], 0) + 1
    print("[FILTER] Hasil:")
    for key, label in reason_txt.items():
        if counts.get(key):
            ex = [it for it in items if it["skip"] == key][:2]
            print(f"         dilewati {counts[key]:>6}  {label}   mis. " +
                  "; ".join(f"{e['rel']}" + (f" ({e['detail']})" if e.get("detail") else "") for e in ex))
    print(f"         AKAN DIIMPOR {len(cands):>4}  -> {img_dir}\\ext_{source}_*.jpg"
          + (f"  (sudah ada {n_prev} dari sumber ini)" if n_prev else ""))
    if n_rf_multi:
        print(f"[FILTER] PERINGATAN: {n_rf_multi} gambar asli punya > 1 salinan .rf. = versi Roboflow DENGAN augmentasi. "
              f"Buat versi baru tanpa augmentasi lalu export ulang (README_finetune.md bagian 10).")
    if args.dhash_max >= 0 and not args.dedupe_with_labels:
        heavy = [(g, n, l) for g, (n, l) in lost_by_group.items() if n >= 10 and l >= n / 2]
        if heavy:
            print(f"[FILTER] Catatan: {len(heavy)} kamera / prefiks kehilangan >= 50 % gambar karena dHash (mis. " +
                  ", ".join(f"{g}: {l}/{n}" for g, n, l in heavy[:4]) + "). Kamera statis? Coba --dedupe-with-labels "
                  "(frame yang kendaraannya berbeda tetap dipakai).")
    by_group: Dict[str, int] = {}
    for it in cands:
        by_group[it["group"]] = by_group.get(it["group"], 0) + 1
    if cands and len(by_group) <= 30:
        print("         per kamera / prefiks: " + ", ".join(f"{g} {n}" for g, n in
                                                           sorted(by_group.items(), key=lambda kv: natural_key(kv[0]))))
    n_q = sum(1 for it in cands if any(b["kind"] == "model" for b in it["boxes"]))
    n_r = sum(1 for it in cands if any(b["review"] for b in it["boxes"]))
    if n_r:
        print(f"         {n_r} gambar berisi kelas yang wajib direview" +
              (f"; {n_q} di antaranya berkelas '?' (dilewati bila best.onnx tidak mendeteksinya)" if n_q else ""))
    crop_pad = args.crop_to_labels if args.crop_to_labels is not None else (preset or {}).get("crop_to_labels", -1)
    mask_px = args.mask_small if args.mask_small is not None else (preset or {}).get("mask_small", 0)
    if holdout:                                   # uji eksternal: gambar utuh, tanpa model, tanpa mask
        crop_pad, mask_px = -1, 0
    model_path = pfd._resolve(args.model) if args.model else pfd.default_model_path()
    est = len(cands) * (pfd.EST_INFER_S.get(model_path.suffix.lower(), 3.4) * (args.imgsz / 1280) ** 2 + EST_IO_S)
    if cands and holdout:
        print(f"[HOLDOUT] Uji eksternal -> {img_dir}: label sumber saja, TANPA best.onnx (tidak condong ke model lama).")
    elif cands:
        print(f"[MODEL] Lengkapi label: {model_path.name} imgsz {args.imgsz}, conf {PRED_CONF}, iou {PRED_IOU}; "
              f"perkiraan mini PC i5-2400S ~{(est + pfd.EST_FIXED_S) / 60:.0f} menit.")
    if args.dry_run:
        print("[DRY-RUN] Tidak ada file yang ditulis.")
        return 0

    filter_csv = review_dir / f"external_filter_{source}.csv"

    def write_filter() -> None:
        rows = [{"file_asli": it["rel"], "split_asal": it["split_asal"],
                 "keputusan": "diimpor" if it.get("written") else ("sudah ada" if it["skip"] == "sudah" else
                                                                  "dilewati" if it["skip"] else "belum diproses"),
                 "alasan": reason_txt.get(it["skip"], "") if it["skip"] else "",
                 "detail": it.get("detail", ""), "gambar": it.get("name", "")} for it in items]
        pfd.write_csv(filter_csv, FILTER_FIELDS, sorted(rows, key=lambda r: natural_key(r["file_asli"])), excel=True)

    def write_sources() -> None:
        n_now = sum(1 for r in pfd.read_csv(review_csv) if r.get("sumber") == source)
        upsert_csv(review_dir / "external_sources.csv", SOURCE_FIELDS, "sumber", [{
            "sumber": source, "preset": args.preset or "", **meta, "folder_asal": str(src),
            "perintah": " ".join(sys.argv[1:]), "impor_terakhir": time.strftime("%Y-%m-%d %H:%M"),
            "n_gambar": n_now}], sort=lambda r: r["sumber"])

    review_dir.mkdir(parents=True, exist_ok=True)
    if holdout:                                   # kerangka folder uji eksternal (tanpa manifest / extract)
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for path, text in ((out / "classes.txt", "\n".join(CLASSES) + "\n"), (lbl_dir / "classes.txt", "\n".join(CLASSES) + "\n"),
                           (out / "data.yaml", HOLDOUT_YAML)):
            if not path.exists():
                pfd._atomic_write_text(path, text)
    write_sources()
    if not cands:
        write_filter()
        print("[IMPOR] Tidak ada gambar baru.")
        return 0

    # ── Lengkapi label + tulis ──
    model = None
    if not holdout:
        print(f"[MODEL] Memuat {model_path} ...")
        model = pfd.load_model(model_path)
    if crop_pad >= 0 or mask_px > 0:
        print(f"[BERSIH] potong atas sampai kotak sumber teratas - {crop_pad} px: {'ya' if crop_pad >= 0 else 'tidak'}; "
              f"kotak best.onnx < {mask_px} px ditutup: {'ya' if mask_px > 0 else 'tidak'}")
    if not args.no_preview:
        (review_dir / PREVIEW_DIR).mkdir(parents=True, exist_ok=True)
    started, n_ok, prio_count = time.perf_counter(), 0, {1: 0, 2: 0, 3: 0}
    box_count = {"asli": [0] * len(CLASSES), "ditambah": [0] * len(CLASSES)}
    try:
        for k, it in enumerate(sorted(cands, key=lambda it: natural_key(it["name"])), 1):
            t_img = time.perf_counter()
            data = it["path"].read_bytes()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                it["skip"], it["detail"] = "gagal_baca", "warna"
                continue
            H, W = img.shape[:2]
            resized = max(W, H) > args.max_side
            if resized:
                s = args.max_side / max(W, H)
                img = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
                H, W = img.shape[:2]
            y0, it_use = 0, it
            if crop_pad >= 0:
                img, y0, it_use = crop_top(it, img, crop_pad)
                H, W = img.shape[:2]
            dets = pfd.predict(model, img, args.imgsz, PRED_CONF, PRED_IOU, args.device) if model else None
            res = complete_labels(it_use, dets, W, H)
            if res["skip"]:
                it["skip"], it["detail"] = res["skip"], res["detail"]
                print(f"[{k}/{len(cands)}] DILEWATI {it['rel']}: {SKIP_REASONS[res['skip']]} ({res['detail']})")
                continue
            res["masked"] = mask_small(img, res, mask_px) if mask_px > 0 else []
            if res["masked"]:
                n_add = sum(1 for b in res["boxes"] if b["src"] == "model")
                res["reasons"] = [(p, t) for p, t in res["reasons"] if "kotak ditambah best.onnx" not in t]
                if n_add:
                    res["reasons"].append((2, f"{n_add} kotak ditambah best.onnx: hapus yang salah, rapatkan yang longgar, "
                                              f"tambahkan kendaraan yang masih terlewat"))
                res["reasons"].append((3, f"{len(res['masked'])} kendaraan kecil (< {mask_px} px) yang hanya ditemukan "
                                          f"best.onnx ditutup (mask), tidak dilabel"))
                res["reasons"].sort(key=lambda r: r[0])
            lines = [ln for ln in (pfd.yolo_line(b["cls"], b["box"], W, H) for b in res["boxes"]) if ln]
            if not lines:
                it["skip"], it["detail"] = "kotak_kecil", ""
                continue
            reasons = res["reasons"] or [(3, "tanpa tanda khusus: tetap lihat sekali, lengkapi kendaraan yang belum "
                                             "berkotak" + (" (label uji: tanpa melihat deteksi model)" if holdout else ""))]
            prio = min(p for p, _ in reasons)
            if it["path"].suffix.lower() in JPEG_EXT and not resized and not y0 and not res["masked"]:
                jpg = data                                         # salinan apa adanya, tanpa kompresi ulang
            else:
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, pfd.JPEG_QUALITY])
                if not ok:
                    it["skip"], it["detail"] = "gagal_baca", "encode jpg"
                    continue
                jpg = enc.tobytes()
            name = it["name"]
            img_path, lbl_path = img_dir / f"{name}.jpg", lbl_dir / f"{name}.txt"
            if img_path.exists() or lbl_path.exists():           # muncul setelah daftar dibuat: jangan ditimpa
                it["skip"], it["detail"] = "sudah", f"{name} sudah ada (tidak ditimpa)"
                continue
            per_cls = [0] * len(CLASSES)
            for b in res["boxes"]:
                per_cls[b["cls"]] += 1
                box_count["asli" if b["src"] == "asli" else "ditambah"][b["cls"]] += 1
            row = {"prioritas": prio, "gambar": name, "sumber": source, "file_asli": it["rel"],
                   "split_asal": it["split_asal"], "sha1_asli": it["sha1"], "lebar": W, "tinggi": H,
                   "potong_atas_px": y0, "n_kotak_ditutup": len(res["masked"]),
                   "n_kotak_asli": sum(1 for b in res["boxes"] if b["src"] == "asli"),
                   "n_kotak_ditambah": sum(1 for b in res["boxes"] if b["src"] == "model"),
                   "n_kotak_dibuang": len(res["dropped"]) + res["n_dup"],
                   "kelas_label": ", ".join(f"{c} {n}" for c, n in zip(CLASSES, per_cls) if n),
                   "alasan_review": " | ".join(f"P{p}: {t}" for p, t in reasons),
                   "diimpor": time.strftime("%Y-%m-%d %H:%M")}
            box_rows = []
            for b in res["boxes"]:
                x1, y1, x2, y2 = pfd.clip_box(b["box"], W, H)
                if x2 - x1 >= 2 and y2 - y1 >= 2:                 # = baris yang ditulis yolo_line
                    box_rows.append({"gambar": name, "i": len(box_rows), "kelas": CLASSES[b["cls"]],
                                     "kelas_sumber": b["src_name"], "asal": "sumber" if b["src"] == "asli" else "best.onnx",
                                     "conf": f"{b['conf']:.3f}" if b.get("conf") is not None else "",
                                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            with DeferInterrupt():
                pfd._atomic_write_bytes(img_path, jpg)
                pfd._atomic_write_text(lbl_path, "\n".join(lines) + "\n")
                replace_rows(review_dir / "external_boxes.csv", BOX_FIELDS, name, box_rows)
                if not args.no_preview:
                    ok, pv = cv2.imencode(".jpg", draw_preview(img, name, res, prio),
                                          [cv2.IMWRITE_JPEG_QUALITY, pfd.PREVIEW_QUALITY])
                    if ok:
                        pfd._atomic_write_bytes(review_dir / PREVIEW_DIR / f"{name}.jpg", pv.tobytes(), durable=False)
                upsert_csv(review_csv, REVIEW_FIELDS, "gambar", [row], sort=review_sort)
            it["written"] = True
            n_ok += 1
            prio_count[prio] += 1
            el = time.perf_counter() - started
            if not holdout or k % 25 == 0 or k == len(cands):
                print(f"[{k}/{len(cands)}] {name}.jpg  asli {row['n_kotak_asli']}, +{row['n_kotak_ditambah']} "
                      f"best.onnx, P{prio}  ({time.perf_counter() - t_img:.1f} s; sisa "
                      f"~{el / k * (len(cands) - k) / 60:.0f} menit)")
    finally:
        write_filter()
        write_sources()

    late = [it for it in cands if not it.get("written")]
    print(f"[IMPOR] {n_ok} gambar ditulis ke {img_dir} (+ label). Review: P1 {prio_count[1]}, P2 {prio_count[2]}, "
          f"P3 {prio_count[3]}." + (f" {len(late)} dilewati saat diproses (lihat {filter_csv.name})." if late else ""))
    print("         kotak sumber : " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, box_count["asli"])))
    print("         ditambah     : " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, box_count["ditambah"])))
    if holdout:
        print(f"[LANGKAH BERIKUT] 1) Review label uji di labelImg ({img_dir}), TANPA melihat deteksi model\n"
              f"                  2) python tools\\eval_external.py check   lalu   pack\n"
              f"                  3) python tools\\eval_external.py eval --old best.onnx --new best_ft1.onnx")
        return 0
    print(f"[LANGKAH BERIKUT] 1) Review SEMUA gambar ext_{source}_* di labelImg (images\\train), urut prioritas di\n"
          f"                     {review_csv}; preview: {review_dir / PREVIEW_DIR}\n"
          f"                  2) python tools\\prepare_finetune_dataset.py check   (gambar ext_ = PERINGATAN "
          f"'tidak ada di manifest.csv', normal)\n"
          f"                  3) python tools\\prepare_finetune_dataset.py pack")
    return 0


def print_presets() -> None:
    for key, p in PRESETS.items():
        print(f"== {key}: {p['judul']}\n   URL     : {p['url']}\n   Lisensi : {p['lisensi']}\n   Sitasi  : {p['sitasi']}")
        if p.get("name_regex"):
            print(f"   Nama    : hanya file yang cocok {p['name_regex']!r} ({p.get('name_reason', '')})")
        for pat, value, note in p["map"]:
            print(f"   {pat:<26} -> {target_txt(parse_target(value, key))}" + (f"\n{'':<33}{note}" if note else ""))
        print()


def parse_args():
    ap = argparse.ArgumentParser(
        description="Impor dataset publik (format YOLO) ke finetune_data/images/train + labels/train (4 kelas).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Contoh" + __doc__.split("Contoh", 1)[1])
    ap.add_argument("src", nargs="?", help="Folder dataset hasil ekstrak zip (Roboflow YOLOv11 / Thai TR1 / YOLO)")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="Tabel peta kelas + metadata sumber (lihat --list-presets)")
    ap.add_argument("--source-name", default=None, help="Nama sumber di ext_<sumber>_... (default: nama preset)")
    ap.add_argument("--classes", default=None,
                    help='Nama kelas sumber berurutan id 0,1,2,..., mis. "car,bus,taxi,bike,pickup,truck,trailer" '
                         "(wajib bila tidak ada data.yaml / classes.txt)")
    ap.add_argument("--map", action="append", default=[],
                    help='Aturan tambahan / pengganti preset: "nama=kelas,nama2=kelas"; kelas: motorcycle|car|bus|'
                         'truck, <kelas>? (+ review), ? (kelas dari best.onnx), drop. Nama boleh pola glob (truk*)')
    ap.add_argument("--only-with", nargs="+", default=None,
                    help="Hanya gambar yang berisi kelas SUMBER ini (nama / pola), mis. --only-with pickup")
    ap.add_argument("--max", type=int, default=0,
                    help="Maksimum TOTAL gambar dari sumber ini di finetune_data (0 = tanpa batas); sampling "
                         "berjarak per kamera / prefiks nama")
    ap.add_argument("--min-side", type=int, default=MIN_SIDE, help=f"Sisi terpanjang minimum (default {MIN_SIDE} px)")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE,
                    help=f"Gambar yang lebih besar diperkecil ke sisi terpanjang ini (default {MAX_SIDE} px)")
    ap.add_argument("--dhash-max", type=int, default=DHASH_MAX,
                    help=f"Hamming dHash maksimum untuk near-duplicate (default {DHASH_MAX}; -1 = mati)")
    ap.add_argument("--crop-to-labels", type=int, default=None,
                    help="Potong bagian atas gambar sampai kotak sumber teratas - N px (kendaraan jauh tanpa label "
                         "terbuang); -1 = tidak. Default: preset (thai_tr1: 12)")
    ap.add_argument("--mask-small", type=int, default=None,
                    help="Kotak tambahan best.onnx dengan sisi pendek < N px ditutup warna latar, tidak dilabel; "
                         "0 = tidak. Default: preset (thai_tr1: 32)")
    ap.add_argument("--dedupe-with-labels", action="store_true",
                    help="Di dalam sumber: near-duplicate hanya dibuang bila kotaknya juga sama (kamera statis). "
                         "Terhadap finetune_data tetap dHash saja")
    ap.add_argument("--skip-pattern", nargs="*", default=[], help="Potongan nama file tambahan yang dilewati")
    ap.add_argument("--model", default=None,
                    help="Model pelengkap label: best.onnx (default bila onnxruntime terpasang) atau best.pt")
    ap.add_argument("--imgsz", type=int, default=PRED_IMGSZ,
                    help=f"imgsz pelengkap label (default {PRED_IMGSZ} = pre-label extract; aplikasi tetap 960)")
    ap.add_argument("--device", default=None, help="Perangkat Ultralytics (default: otomatis)")
    ap.add_argument("--out", default=str(ROOT / "finetune_data"), help="Folder hasil extract (default finetune_data)")
    ap.add_argument("--split", default="train", help="Hanya train yang diterima (val / test ditolak)")
    ap.add_argument("--holdout", action="store_true",
                    help=f"Uji EKSTERNAL: tulis ke {HOLDOUT_DIR}\\images\\test (bukan finetune_data), label sumber saja, "
                         "tanpa best.onnx. Pasangkan dengan --groups; impor train memakai --exclude-groups yang sama")
    ap.add_argument("--holdout-out", default=None, help=f"Folder uji eksternal (default <root>\\{HOLDOUT_DIR})")
    ap.add_argument("--groups", nargs="+", default=None,
                    help="Hanya kamera / prefiks ini (mis. cam03 cam11), dipisah spasi atau koma")
    ap.add_argument("--exclude-groups", nargs="+", default=None, help="Lewati kamera / prefiks ini")
    ap.add_argument("--list-groups", action="store_true", help="Dengan --dry-run: cetak jumlah gambar + kotak per kamera")
    ap.add_argument("--url", default=None, help="URL sumber (menimpa preset; untuk external_sources.csv)")
    ap.add_argument("--license", default=None, help="Lisensi sumber (menimpa preset)")
    ap.add_argument("--citation", default=None, help="Sitasi sumber (menimpa preset)")
    ap.add_argument("--no-preview", action="store_true", help="Tanpa review/preview_external/*.jpg")
    ap.add_argument("--dry-run", action="store_true", help="Hanya peta kelas, hasil filter, dan perkiraan waktu")
    ap.add_argument("--list-presets", action="store_true", help="Cetak tabel preset lalu keluar")
    return ap.parse_args()


def main() -> int:
    pfd._safe_stdout()
    args = parse_args()
    if args.list_presets:
        print_presets()
        return 0
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\n[DIHENTIKAN] Gambar yang sudah selesai tetap utuh dan tercatat di external_review.csv. Jalankan "
              "perintah yang sama lagi untuk melanjutkan.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
