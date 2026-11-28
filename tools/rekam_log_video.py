"""
tools/rekam_log_video.py
─────────────────────────────────────────────────────────────────
Buat log .txt + screenshot pelanggaran untuk SATU file video uji, dengan format
dan aturan yang sama seperti log sesi kamera (backend/live_session.py), supaya
hasil uji video bisa dibandingkan dengan uji kamera langsung (CCTV).

Backend TIDAK diubah. Alat ini menjalankan VideoProcessor ASLI (tanpa FastAPI,
tanpa TTS), sama seperti tools/replay_harness.py. Di setiap tick ia hanya
MENGAMATI record parkir (membungkus _build_alerts tanpa mengubah hasilnya), lalu
mencatat dengan fungsi backend yang sama seperti sesi kamera:
  - baris kendaraan saat record dihapus ("pergi dari zona"), saat mulai bergerak
    lagi ("bergerak lagi"), atau saat video selesai; waktu selesai =
    stop_end_second(), status = status_for_duration(), segitiga ada/tidak ada/belum dicek;
  - screenshot pelanggaran: pelanggar pertama langsung, lalu tiap SCREENSHOT_INTERVAL
    (300) detik video selama masih ada pelanggar; daftar pelanggar = yang terlihat
    + yang baru tertutup <= VIOLATOR_HIDDEN_GRACE detik.
Waktu di log = detik video (bukan jam dinding), karena sumbernya file.

Model, imgsz, tracker, ambang, dan tick step mengikuti backend (default sama dengan
start_minipc.bat: best_ft1.onnx, PARKING_TICK_STEP=2). Zona: seluruh frame.
Hentikan backend yang sedang berjalan dulu supaya CPU tidak terbagi.

Contoh (dari root project, di environment aplikasi):
  python tools\\rekam_log_video.py --video uploads\\input3.mp4 --out-dir hasil\\V03_input3
"""
import argparse, copy, json, math, os, statistics, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def hms(s: int) -> str:
    s = max(0, int(s)); return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main():
    ap = argparse.ArgumentParser(description="Log .txt + screenshot pelanggaran untuk file video uji.")
    ap.add_argument("--video", required=True, help="File video (relatif ke root project)")
    ap.add_argument("--out-dir", required=True, help="Folder hasil (log, screenshot, rekaman tick)")
    ap.add_argument("--model", default=os.environ.get("PARKING_VEHICLE_MODEL", "best_ft1.onnx"))
    ap.add_argument("--tick-step", default=os.environ.get("PARKING_TICK_STEP", "2"))
    args = ap.parse_args()

    os.chdir(ROOT)
    os.environ.update({"ENABLE_TTS": "false", "YOLO_OFFLINE": "true",
                       "PARKING_VEHICLE_MODEL": args.model, "PARKING_TICK_STEP": str(args.tick_step)})
    sys.path.insert(0, str(ROOT))

    import cv2
    import numpy as np
    from backend.shared import SharedState
    from backend import processor as P
    from backend.live_session import COLUMNS, STATUS_TEXT, _row, format_duration

    step = int(args.tick_step)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    n_ticks = math.ceil(dur / step)
    out = Path(args.out_dir); shot_dir = out / "screenshot"
    shot_dir.mkdir(parents=True, exist_ok=True)

    lines_out, rows, shots_meta = [], [], []          # (detik, urutan, teks)
    st = {"prev": None, "prev_s": None, "last_shot": -9999, "snap": None}

    def log_stop(lid, rec, end, reason, at):
        if rec.parked_since is None:
            return
        end = max(rec.parked_since, end)
        tri = ("ada" if rec.triangle_found else "tidak ada") if rec.triangle_checked else "belum dicek"
        status = P.status_for_duration(end - rec.parked_since, rec)
        rows.append({"lid": lid, "kendaraan": P.describe_vehicle(rec), "jenis": P.bahasa_label(rec.cls_name),
                     "warna": P.warna_label(rec.color_name) if rec.color_name.lower() != "unknown" else "tidak diketahui",
                     "zona": rec.roi_idx + 1, "mulai": rec.parked_since, "selesai": end,
                     "durasi": end - rec.parked_since, "status": status, "segitiga": tri, "alasan": reason})
        lines_out.append((at, 1, _row((0, f"LID-{lid:02d}", P.describe_vehicle(rec), rec.roi_idx + 1,
                          f"detik {rec.parked_since} ({hms(rec.parked_since)})", f"detik {end} ({hms(end)})",
                          format_duration(end - rec.parked_since), STATUS_TEXT.get(status, status), tri, reason))))

    def save_shot(jpeg: bytes, second: int, recs):
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        lines = [f"LID-{lid:02d} {P.describe_vehicle(r)} - zona {r.roi_idx + 1} - "
                 f"berhenti {P.get_elapsed_seconds(r, second)} dtk" for lid, r in recs[:8]]
        if len(recs) > 8:
            lines.append(f"... dan {len(recs) - 8} kendaraan lain")
        text = [f"PELANGGARAN PARKIR - detik video {second} ({hms(second)})"] + lines
        h = img.shape[0]; top = max(0, h - 30 * len(text) - 14)       # sama dengan live_session.screenshot
        img[top:h] = (img[top:h] * 0.35).astype(img.dtype)
        for i, t in enumerate(text):
            cv2.putText(img, t, (16, top + 28 + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75 if i == 0 else 0.62, (0, 0, 255) if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
        name = f"pelanggaran_detik{second:04d}.jpg"
        cv2.imwrite(str(shot_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        lines_out.append((second, 0, f"[detik {second:4d} | {hms(second)}] Screenshot pelanggaran ({len(lines)} baris): {name}"))
        shots_meta.append({"detik": second, "file": name, "pelanggar": lines})

    # Pengamat: salinan record parkir tiap tick (hasil _build_alerts tidak diubah)
    orig_build = P.VideoProcessor._build_alerts

    def observe(self, parked_records, logic_second):
        st["snap"] = (logic_second, {lid: copy.deepcopy(r) for lid, r in parked_records.items()})
        return orig_build(self, parked_records, logic_second)
    P.VideoProcessor._build_alerts = observe

    class RecShared(SharedState):
        def __init__(self):
            super().__init__()
            self.rec, self.done, self._jpeg = [], threading.Event(), None

        def set_frame(self, jpeg):
            self._jpeg = jpeg
            super().set_frame(jpeg)

        def set_proc_tick(self, tick, tick_ms):
            super().set_proc_tick(tick, tick_ms)
            if tick > n_ticks or st["snap"] is None:
                if tick >= n_ticks: self.done.set()
                return
            second, recs = st["snap"]
            prev, prev_s = st["prev"], st["prev_s"]
            if prev is not None:
                for lid, pr in prev.items():
                    cur = recs.get(lid)
                    if cur is None:                                      # record dihapus
                        log_stop(lid, pr, P.stop_end_second(pr, prev_s), "pergi dari zona", second)
                    elif pr.parked_since is not None and cur.parked_since != pr.parked_since:
                        end = cur.moving_since if cur.moving_since is not None else P.stop_end_second(pr, prev_s)
                        log_stop(lid, pr, end, "bergerak lagi", second)
            st["prev"], st["prev_s"] = recs, second
            alerts = [dict(a) for a in self.get_alerts()]
            self.rec.append({"tick": tick, "detik": second, "tick_ms": tick_ms, "alerts": alerts})
            # Bukti tambahan (BUKAN keluaran sistem): frame beranotasi saat sebuah kendaraan
            # pertama kali menjadi peringatan / pelanggaran / aman, untuk verifikasi manual
            for a in alerts:
                r = recs.get(a["id"])
                if r is None or r.parked_since is None or a["status"] not in ("warning", "violation", "safe"):
                    continue
                key = (a["id"], r.parked_since, a["status"])
                if key not in st.setdefault("bukti", set()) and self._jpeg:
                    st["bukti"].add(key)
                    (out / "bukti_frame").mkdir(exist_ok=True)
                    nm = f"detik{second:04d}_LID{a['id']:02d}_{ {'warning': 'peringatan', 'violation': 'pelanggaran', 'safe': 'aman'}[a['status']] }.jpg"
                    (out / "bukti_frame" / nm.replace(" ", "")).write_bytes(self._jpeg)
            # Screenshot (aturan processor.py:2410-2422 + daftar announce)
            viol = [(lid, r) for lid, r in recs.items() if r.parked_since is not None and not r.triangle_found
                    and P.get_elapsed_seconds(r, second) >= P.ILLEGAL_PARKING_SECONDS]
            if not viol:
                st["last_shot"] = -9999
            else:
                ann = sorted([(lid, r) for lid, r in viol if r.hidden_since is None
                              or second - r.hidden_since <= P.VIOLATOR_HIDDEN_GRACE],
                             key=lambda v: (v[1].parked_since, v[0]))
                if ann and second - st["last_shot"] >= P.SCREENSHOT_INTERVAL and self._jpeg:
                    save_shot(self._jpeg, second, ann)
                    st["last_shot"] = second
            if tick >= n_ticks:
                self.done.set()

    shared = RecShared()
    proc = P.VideoProcessor(shared)
    th = threading.Thread(target=proc.run, daemon=True)
    th.start()
    shared.set_source({"type": "video", "path": args.video}, "auto")
    t0 = time.time()
    shared.done.wait(timeout=n_ticks * 8 + 180)
    proc.stop(); th.join(timeout=10)
    wall = round(time.time() - t0, 1)

    # Video selesai: semua yang masih berhenti dicatat sampai tick terakhir (seperti _log_all_stops)
    if st["prev"] is not None:
        last = st["prev_s"]
        for lid, r in sorted(st["prev"].items(), key=lambda kv: (kv[1].parked_since or 0, kv[0])):
            if r.parked_since is not None:
                log_stop(lid, r, P.stop_end_second(r, last), "video selesai", last + 0.5)

    lines_out.sort(key=lambda x: (x[0], x[1])); body, no = [], 0
    for _, kind, text in lines_out:
        if kind == 1:
            no += 1; text = f"{no:<4}" + text[4:]
        body.append(text)
    counts = {}
    for r in rows: counts[r["status"]] = counts.get(r["status"], 0) + 1
    parts = [f"{counts[k]} {STATUS_TEXT[k].lower()}" for k in STATUS_TEXT if counts.get(k)]
    tick_ms = [r["tick_ms"] for r in shared.rec[1:] if r.get("tick_ms")]
    name = Path(args.video).name
    head = [
        "LOG DETEKSI PARKIR LIAR - FILE VIDEO (direkam ulang offline dengan VideoProcessor asli)",
        f"Video        : {name} ({round(dur, 1)} dtk, {vw}x{vh}, {round(fps, 2)} fps)",
        f"Model        : {args.model}, imgsz {P.VEHICLE_IMGSZ}, conf {P.VEHICLE_CONF}; segitiga {P.TRIANGLE_MODEL_PATH}",
        "Zona         : seluruh frame",
        f"Aturan       : peringatan >= {P.PARKING_CHECK_SECONDS} dtk berhenti, pelanggaran >= "
        f"{P.ILLEGAL_PARKING_SECONDS} dtk tanpa segitiga pengaman",
        f"Waktu        : detik video (bukan jam dinding); 1 tick = {step} detik video; {len(shared.rec)} tick",
        "Dicatat      : setiap kendaraan yang sudah berhenti di zona, saat ia pergi, bergerak lagi,",
        "               atau video selesai. Durasi = lama kendaraan terlacak berhenti di zona.",
        "",
        _row(n for n, _ in COLUMNS),
        "-" * 196,
    ]
    tail = [f"[detik {int(st['prev_s'] or 0):4d} | {hms(st['prev_s'] or 0)}] Video selesai.",
            f"Ringkasan: {len(rows)} kendaraan tercatat" + (f": {', '.join(parts)}" if parts else "") +
            f"; {len(shots_meta)} screenshot pelanggaran.",
            f"Waktu proses mini PC: {wall} dtk untuk {round(dur, 1)} dtk video; median tick "
            f"{round(statistics.median(tick_ms)) if tick_ms else '-'} ms.", ""]
    stem = Path(name).stem
    (out / f"log_deteksi_{stem}.txt").write_text("\n".join(head + body + tail), encoding="utf-8")
    json.dump({"video": args.video, "model": args.model, "tick_step": step, "durasi_video": round(dur, 1),
               "waktu_proses_dtk": wall, "median_tick_ms": round(statistics.median(tick_ms)) if tick_ms else None,
               "kendaraan": rows, "screenshot": shots_meta, "ticks": shared.rec},
              open(out / f"rekaman_tick_{stem}.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(f"{name}: {len(shared.rec)} tick, {len(rows)} kendaraan, {len(shots_meta)} screenshot, {wall} s -> {out}")


if __name__ == "__main__":
    main()
