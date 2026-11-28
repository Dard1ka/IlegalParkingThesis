"""
tools/eval_external.py
─────────────────────────────────────────────────────────────────
UJI EKSTERNAL pickup / truk tampak DEPAN dan BELAKANG: gambar dataset publik dari kamera yang
TIDAK PERNAH dilatih (dibuat dengan `import_external_dataset.py --holdout`, folder
finetune_ext_test\\). Melengkapi kriteria A-D (README_finetune.md bagian 5) dengan kriteria E.

Perintah:
  check  periksa label (format, kelas, kotak ganda) + cakupan pandangan di views.csv.
  views  buat potongan (crop) setiap kotak truck ke review\\crops\\ dan baris views.csv yang
         pandangannya masih kosong (depan / belakang / samping / tidak_jelas) untuk diisi reviewer.
  eval   bandingkan dua model dengan SETELAN APLIKASI (imgsz 960, conf 0,25, iou 0,5; deteksi saja):
         recall, kelas benar, FP/frame, duplikat/frame, dan untuk kotak truck per pandangan:
         terdeteksi (kelas apa pun) dan terdeteksi SEBAGAI truck. Gambar berdampingan untuk kotak
         truck yang hasilnya berbeda.
  pack   kemas menjadi finetune_ext_test.zip untuk sel E notebook (Google Drive MyDrive/FT_PARKIR/).

Kriteria E (ditetapkan SEBELUM evaluasi; tercetak di ringkasan):
  E1 tiap pandangan (depan, belakang): "sebagai truck" model baru >= model lama - 0,02 (tidak memburuk)
  E2 rata-rata "sebagai truck" depan + belakang model baru > model lama (membaik)
  E3 recall semua kendaraan turun <= 0,02 dan FP/frame naik <= 0,10 (sama dengan kriteria C)
  Target informatif: "sebagai truck" >= 0,80 di tiap pandangan.

Contoh (dari root project, environment aplikasi):
  python tools\\eval_external.py check
  python tools\\eval_external.py views
  python tools\\eval_external.py eval --old best.onnx --new best_ft1.onnx
  python tools\\eval_external.py pack
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # juga saat dijalankan dengan `python -I`
import prepare_finetune_dataset as pfd
from prepare_finetune_dataset import APP_CONF, APP_IMGSZ, APP_IOU, CLASSES, CLS_ID, ROOT, iou

DATA_DEFAULT = ROOT / "finetune_ext_test"
TRUCK        = CLS_ID["truck"]
VIEWS        = ("depan", "belakang", "samping", "tidak_jelas")
VIEW_IOU     = 0.70          # kotak label <-> baris views.csv / external_boxes.csv dianggap kotak yang sama
CROP_PAD     = 0.15          # crop kotak + 15 % tiap sisi
E_DROP, E_RECALL_DROP, E_FP_RISE, E_TARGET = 0.02, 0.02, 0.10, 0.80
VIEW_FIELDS  = ["gambar", "x1", "y1", "x2", "y2", "kelas", "kelas_sumber", "pandangan", "muatan", "oleh", "catatan"]
BAND_PAD     = 12            # eval: prediksi yang seluruhnya di atas kotak label teratas - 12 px diabaikan (lihat --full-image)


def images_of(data: Path) -> List[Path]:
    return sorted((data / "images" / "test").glob("*.jpg"))


def load_gt(data: Path, img: Path, W: int, H: int):
    lbl = data / "labels" / "test" / f"{img.stem}.txt"
    if not lbl.exists():
        return None, [f"{img.name}: belum ada file label"]
    return pfd.parse_label(lbl, W, H)


def image_size(path: Path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (im.shape[1], im.shape[0]) if im is not None else (None, None)


def box_info(data: Path) -> Dict[str, List[dict]]:
    """views.csv (pandangan) + review/external_boxes.csv (kelas sumber), per gambar."""
    info: Dict[str, List[dict]] = {}
    for row in pfd.read_csv(data / "review" / "external_boxes.csv"):
        info.setdefault(row["gambar"], []).append({"box": [float(row[k]) for k in ("x1", "y1", "x2", "y2")],
                                                   "kelas_sumber": row.get("kelas_sumber", ""), "pandangan": ""})
    for row in pfd.read_csv(data / "views.csv"):
        b = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
        rows = info.setdefault(row["gambar"], [])
        m = max(rows, key=lambda r: iou(r["box"], b), default=None)
        if m is not None and iou(m["box"], b) >= VIEW_IOU:
            m["pandangan"] = row.get("pandangan", "")
            m["kelas_sumber"] = m["kelas_sumber"] or row.get("kelas_sumber", "")
        else:
            rows.append({"box": b, "kelas_sumber": row.get("kelas_sumber", ""), "pandangan": row.get("pandangan", "")})
    return info


def lookup(info: Dict[str, List[dict]], name: str, box) -> dict:
    m = max(info.get(name, []), key=lambda r: iou(r["box"], box), default=None)
    if m is None or iou(m["box"], box) < VIEW_IOU:
        return {"kelas_sumber": "", "pandangan": ""}
    return m


# ══════════════════════════════════════════════════════════════
# CHECK / VIEWS / PACK
# ══════════════════════════════════════════════════════════════

def cmd_check(args) -> int:
    data = Path(args.data)
    errors, warns = [], []
    names = [l.strip() for l in (data / "classes.txt").read_text(encoding="utf-8-sig").splitlines() if l.strip()] \
        if (data / "classes.txt").exists() else CLASSES
    if names != CLASSES:
        errors.append(f"classes.txt {names} != {CLASSES}")
    imgs = images_of(data)
    if not imgs:
        print(f"[CHECK] Tidak ada gambar di {data / 'images' / 'test'}")
        return 1
    info = box_info(data)
    count, n_truck, views = [0] * len(CLASSES), 0, {v: 0 for v in VIEWS + ("",)}
    for img in imgs:
        W, H = image_size(img)
        if W is None:
            errors.append(f"{img.name}: gambar tidak terbaca")
            continue
        gt, errs = load_gt(data, img, W, H)
        errors += [f"{img.stem}: {e}" for e in errs]
        if gt is None:
            continue
        if not gt:
            warns.append(f"{img.stem}: label kosong")
        for i, (c, b) in enumerate(gt):
            count[c] += 1
            if c == TRUCK:
                n_truck += 1
                v = lookup(info, img.stem, b)["pandangan"]
                views[v if v in views else ""] += 1
            for j in range(i + 1, len(gt)):
                if iou(b, gt[j][1]) >= pfd.CHECK_DUP_IOU:
                    warns.append(f"{img.stem}: kotak ganda? {CLASSES[c]} & {CLASSES[gt[j][0]]} IoU {iou(b, gt[j][1]):.2f}")
    print(f"[CHECK] {data}: {len(imgs)} gambar | " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, count)))
    print(f"        kotak truck {n_truck}: " + ", ".join(f"{v} {n}" for v, n in views.items() if v) +
          f", BELUM DIISI {views['']}")
    if views[""]:
        warns.append(f"{views['']} kotak truck belum punya pandangan di views.csv (jalankan 'views' lalu isi kolom pandangan)")
    print(f"ERROR: {len(errors)}")
    for e in errors[:40]:
        print(f"  {e}")
    print(f"PERINGATAN: {len(warns)}")
    for w in warns[:40]:
        print(f"  {w}")
    print("[CHECK] " + ("GAGAL: perbaiki semua ERROR." if errors else "OK."))
    return 1 if errors else 0


def cmd_views(args) -> int:
    """Crop tiap kotak truck + baris views.csv kosong; baris yang sudah terisi dipertahankan."""
    data = Path(args.data)
    crops = data / "review" / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    old = pfd.read_csv(data / "views.csv")
    if args.from_json:                       # pandangan dari file review per gambar: {"boxes": [{"cls", "box", "view"}]}
        import json
        for p in sorted(Path(args.from_json).glob("ext_*.json")):
            if not (data / "images" / "test" / f"{p.stem}.jpg").exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8-sig"))
            for b in d.get("boxes", []) if isinstance(d, dict) else d:
                if b.get("view") not in VIEWS:
                    continue
                prev = next((r for r in old if r["gambar"] == p.stem and
                             iou([float(r[k]) for k in ("x1", "y1", "x2", "y2")], b["box"]) >= VIEW_IOU), None)
                if prev is None:
                    x1, y1, x2, y2 = (int(round(v)) for v in b["box"])
                    old.append({"gambar": p.stem, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "kelas": b.get("cls", ""),
                                "kelas_sumber": "", "pandangan": b["view"], "muatan": "", "oleh": args.who, "catatan": ""})
                elif not prev.get("pandangan"):
                    prev.update(pandangan=b["view"], oleh=args.who)
    info = box_info(data)
    rows, n_new = [], 0
    for img in images_of(data):
        im = cv2.imread(str(img), cv2.IMREAD_COLOR)
        if im is None:
            continue
        H, W = im.shape[:2]
        gt, _ = load_gt(data, img, W, H)
        for i, (c, b) in enumerate(gt or []):
            if c != TRUCK and not args.all:
                continue
            prev = next((r for r in old if r["gambar"] == img.stem and
                         iou([float(r[k]) for k in ("x1", "y1", "x2", "y2")], b) >= VIEW_IOU), None)
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            if prev is not None:
                rows.append(dict(prev, x1=x1, y1=y1, x2=x2, y2=y2, kelas=CLASSES[c]))
            else:
                rows.append({"gambar": img.stem, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "kelas": CLASSES[c],
                             "kelas_sumber": lookup(info, img.stem, b)["kelas_sumber"], "pandangan": "",
                             "muatan": "", "oleh": "", "catatan": ""})
                n_new += 1
            px, py = int((x2 - x1) * CROP_PAD) + 8, int((y2 - y1) * CROP_PAD) + 8
            crop = im[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)]
            if crop.size:
                cv2.imwrite(str(crops / f"{img.stem}__{x1}_{y1}_{x2}_{y2}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    pfd.write_csv(data / "views.csv", VIEW_FIELDS, rows, excel=True)
    empty = sum(1 for r in rows if not r.get("pandangan"))
    print(f"[VIEWS] {len(rows)} kotak ({n_new} baru) -> {data / 'views.csv'}; crop di {crops}. "
          f"Pandangan belum diisi: {empty}. Isi kolom pandangan dengan: {', '.join(VIEWS)}.")
    return 0


def cmd_pack(args) -> int:
    data = Path(args.data)
    rc = cmd_check(args)
    if rc and not args.ignore_errors:
        print("[PACK] Dibatalkan karena check gagal.")
        return rc
    zip_path = Path(args.zip) if args.zip else data.with_suffix(".zip")
    tmp = zip_path.with_name(f".{zip_path.name}.{os.getpid()}.tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w") as z:
        for rel in ("data.yaml", "classes.txt", "views.csv", "review/external_boxes.csv", "review/external_sources.csv",
                    "review/external_review.csv"):
            if (data / rel).exists():
                z.write(data / rel, rel, compress_type=zipfile.ZIP_DEFLATED)
        for img in images_of(data):
            z.write(img, f"images/test/{img.name}", compress_type=zipfile.ZIP_STORED)
            lbl = data / "labels" / "test" / f"{img.stem}.txt"
            if lbl.exists():
                z.write(lbl, f"labels/test/{lbl.name}", compress_type=zipfile.ZIP_DEFLATED)
            n += 1
    os.replace(tmp, zip_path)
    print(f"[PACK] {n} gambar -> {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB). "
          f"Unggah ke Google Drive: MyDrive/FT_PARKIR/{zip_path.name}")
    return 0


# ══════════════════════════════════════════════════════════════
# EVAL
# ══════════════════════════════════════════════════════════════

def cmd_eval(args) -> int:
    data = Path(args.data)
    imgs = images_of(data)
    if args.limit:
        imgs = imgs[::max(1, len(imgs) // args.limit)][:args.limit]
    old_path, new_path = pfd._resolve(args.old), pfd._resolve(args.new)
    est = len(imgs) * (pfd.EST_APP_S.get(old_path.suffix.lower(), 1.9) + pfd.EST_APP_S.get(new_path.suffix.lower(), 1.9))
    print(f"[EVAL] {len(imgs)} gambar uji eksternal, {old_path.name} vs {new_path.name}, imgsz {APP_IMGSZ} conf {APP_CONF} "
          f"iou {APP_IOU} (setelan aplikasi); perkiraan mini PC ~{est / 60:.0f} menit.")
    models = {"lama": pfd.load_model(old_path), "baru": pfd.load_model(new_path)}
    info = box_info(data)
    tag_name = lambda p: p.name.replace(".", "_")
    rep = Path(args.report_dir) if args.report_dir else data / "eval" / f"{tag_name(old_path)}_vs_{tag_name(new_path)}"
    (rep / "berbeda").mkdir(parents=True, exist_ok=True)
    tot = {t: {"frame": 0, "gt": 0, "tp": 0, "cls_ok": 0, "fp": 0, "dup": 0} for t in models}
    box_rows, t0 = [], time.perf_counter()
    for k, img_path in enumerate(imgs, 1):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        gt, errs = load_gt(data, img_path, W, H)
        if gt is None or errs:
            print(f"[EVAL] {img_path.stem}: label belum ada / rusak, dilewati")
            continue
        preds, evs = {}, {}
        top = min((b[1] for _, b in gt), default=0) - BAND_PAD     # dataset sumber tidak melabel kendaraan jauh
        for tag, m in models.items():
            preds[tag] = [d for d in pfd.predict(m, img, APP_IMGSZ, APP_CONF, APP_IOU, args.device)
                          if args.full_image or d["box"][3] > top]
            ev = evs[tag] = pfd.eval_frame(preds[tag], gt)
            t = tot[tag]
            t["frame"] += 1
            for key in ("gt", "tp", "cls_ok", "fp", "dup"):
                t[key] += ev[key]
        differ = False
        for gi, (c, b) in enumerate(gt):
            meta = lookup(info, img_path.stem, b)
            row = {"gambar": img_path.stem, "i": gi, "kelas": CLASSES[c], "kelas_sumber": meta["kelas_sumber"],
                   "pandangan": meta["pandangan"] or "tidak_diketahui",
                   "lebar_px": int(b[2] - b[0]), "tinggi_px": int(b[3] - b[1])}
            for tag in models:
                pc = evs[tag]["matched"].get(gi)
                row[tag] = CLASSES[pc] if pc is not None else "-"
            differ |= c == TRUCK and row["lama"] != row["baru"]
            box_rows.append(row)
        if differ:
            panels = [pfd._draw_panel(img, preds["lama"], gt, f"LAMA {old_path.name}"),
                      pfd._draw_panel(img, preds["baru"], gt, f"BARU {new_path.name}")]
            s = min(1.0, 960 / W)
            panels = [cv2.resize(p, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) for p in panels]
            ok, enc = cv2.imencode(".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                pfd._atomic_write_bytes(rep / "berbeda" / f"{img_path.stem}.jpg", enc.tobytes(), durable=False)
        if k % 20 == 0 or k == len(imgs):
            print(f"[EVAL] {k}/{len(imgs)} gambar, {(time.perf_counter() - t0) / 60:.1f} menit", flush=True)

    def rate(rows, tag, truck_only=False):
        n = len(rows)
        hit = sum(1 for r in rows if r[tag] != "-")
        as_truck = sum(1 for r in rows if r[tag] == "truck")
        return n, (hit / n if n else float("nan")), (as_truck / n if n else float("nan"))

    lines = [f"UJI EKSTERNAL {old_path.name} (lama) vs {new_path.name} (baru) - imgsz {APP_IMGSZ}, conf {APP_CONF}, "
             f"iou {APP_IOU} (setelan aplikasi, deteksi saja)", f"Folder: {data}",
             "Prediksi dihitung " + ("di seluruh gambar" if args.full_image else
                                     f"hanya di bawah kotak label teratas - {BAND_PAD} px (kendaraan jauh tidak dilabel sumber)"), ""]
    for tag, t in tot.items():
        n = max(1, t["frame"])
        lines.append(f"{tag:<4} {t['frame']} gambar | recall {t['tp'] / max(1, t['gt']):.3f} | kelas benar "
                     f"{t['cls_ok'] / max(1, t['tp']):.3f} | FP/frame {t['fp'] / n:.2f} | duplikat/frame {t['dup'] / n:.2f}")
    lines += ["", "Kotak truck (pickup / truk) per pandangan: terdeteksi (kelas apa pun) | SEBAGAI truck"]
    trucks = [r for r in box_rows if r["kelas"] == "truck"]
    res: Dict[str, Dict[str, float]] = {}
    for view in ("depan", "belakang", "samping", "tidak_jelas", "tidak_diketahui"):
        rows = [r for r in trucks if r["pandangan"] == view]
        if not rows:
            continue
        parts = []
        for tag in models:
            n, hit, tr = rate(rows, tag)
            res.setdefault(view, {})[tag] = tr
            parts.append(f"{tag} {hit:.3f} | {tr:.3f}")
        lines.append(f"  {view:<16} {len(rows):>4} kotak   " + "   ".join(parts))
    for src in sorted({r["kelas_sumber"] for r in trucks if r["kelas_sumber"]}):
        rows = [r for r in trucks if r["kelas_sumber"] == src]
        lines.append(f"  sumber {src:<9} {len(rows):>4} kotak   " +
                     "   ".join(f"{tag} {rate(rows, tag)[1]:.3f} | {rate(rows, tag)[2]:.3f}" for tag in models))

    # Kriteria E (ditetapkan sebelum evaluasi)
    lines.append("")
    e1 = all(res.get(v, {}).get("baru", 0) >= res.get(v, {}).get("lama", 0) - E_DROP for v in ("depan", "belakang")
             if v in res)
    have = [v for v in ("depan", "belakang") if v in res]
    e2 = bool(have) and sum(res[v]["baru"] for v in have) > sum(res[v]["lama"] for v in have)
    ro = tot["lama"]["tp"] / max(1, tot["lama"]["gt"])
    rn = tot["baru"]["tp"] / max(1, tot["baru"]["gt"])
    fo = tot["lama"]["fp"] / max(1, tot["lama"]["frame"])
    fn = tot["baru"]["fp"] / max(1, tot["baru"]["frame"])
    e3 = rn >= ro - E_RECALL_DROP and fn <= fo + E_FP_RISE
    missing = [v for v in ("depan", "belakang") if v not in res]
    lines.append(f"E1 tiap pandangan 'sebagai truck' baru >= lama - {E_DROP}: {'LOLOS' if e1 else 'GAGAL'}"
                 + (f" (tanpa kotak {', '.join(missing)}: isi views.csv)" if missing else ""))
    lines.append(f"E2 rata-rata depan+belakang membaik: {'LOLOS' if e2 else 'GAGAL'}")
    lines.append(f"E3 recall {ro:.3f} -> {rn:.3f}, FP/frame {fo:.2f} -> {fn:.2f}: {'LOLOS' if e3 else 'GAGAL'}")
    lines.append(f"Target informatif 'sebagai truck' >= {E_TARGET:.2f}: " + ", ".join(
        f"{v} {res[v]['baru']:.3f} ({'tercapai' if res[v]['baru'] >= E_TARGET else 'belum'})" for v in have))
    lines.append(f"KRITERIA E: {'LOLOS' if e1 and e2 and e3 and not missing else 'GAGAL / BELUM LENGKAP'}")
    lines.append(f"\nGambar berdampingan (kotak truck yang hasilnya berbeda): {rep / 'berbeda'}")
    report = "\n".join(lines)
    print("\n" + report)
    pfd._atomic_write_text(rep / "ringkasan.txt", report + "\n", "utf-8-sig")
    fields = ["gambar", "i", "kelas", "kelas_sumber", "pandangan", "lebar_px", "tinggi_px", "lama", "baru"]
    pfd.write_csv(rep / "per_kotak.csv", fields, box_rows, excel=True)
    print(f"[EVAL] Ringkasan: {rep / 'ringkasan.txt'} | per kotak: {rep / 'per_kotak.csv'}")
    return 0


def parse_args():
    ap = argparse.ArgumentParser(description="Uji eksternal pickup / truk tampak depan & belakang (kriteria E).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=str(DATA_DEFAULT), help=f"Folder uji eksternal (default {DATA_DEFAULT})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", parents=[common], help="Periksa label + cakupan pandangan")
    vw = sub.add_parser("views", parents=[common], help="Crop kotak truck + views.csv untuk diisi pandangannya")
    vw.add_argument("--all", action="store_true", help="Semua kelas, bukan hanya truck")
    vw.add_argument("--from-json", default=None,
                    help='Ambil pandangan dari folder file review per gambar (<gambar>.json, kunci "view" per kotak)')
    vw.add_argument("--who", default="reviewer", help="Isi kolom 'oleh' untuk pandangan dari --from-json")
    ev = sub.add_parser("eval", parents=[common], help="Lama vs baru dengan setelan aplikasi (960 / 0,25 / 0,5)")
    ev.add_argument("--old", default="best.onnx")
    ev.add_argument("--new", required=True)
    ev.add_argument("--device", default=None)
    ev.add_argument("--limit", type=int, default=0, help="Uji cepat: maksimum N gambar (diambil merata)")
    ev.add_argument("--report-dir", default=None)
    ev.add_argument("--full-image", action="store_true",
                    help="Hitung prediksi di seluruh gambar (default: abaikan prediksi di atas kotak label teratas, karena "
                         "dataset sumber tidak melabel kendaraan jauh -> FP palsu)")
    pk = sub.add_parser("pack", parents=[common], help="check lalu zip untuk Google Drive")
    pk.add_argument("--zip", default=None)
    pk.add_argument("--ignore-errors", action="store_true")
    return ap.parse_args()


def main() -> int:
    pfd._safe_stdout()
    args = parse_args()
    return {"check": cmd_check, "views": cmd_views, "eval": cmd_eval, "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
