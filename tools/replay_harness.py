"""
tools/replay_harness.py
─────────────────────────────────────────────────────────────────
Jalankan VideoProcessor ASLI (tanpa FastAPI, tanpa TTS) pada satu file video,
satu putaran penuh, lalu rekam alert dashboard di SETIAP tick ke JSON. Dipakai
untuk membandingkan logika/model sebelum dan sesudah perubahan secara
deterministik (lihat tools/compare_runs.py).

Contoh (dari root project, di environment aplikasi):
  python tools\\replay_harness.py --video input4.mp4 --out hasil\\baru_input4.json
  python tools\\replay_harness.py --code-root D:\\salinan_lama --video input4.mp4 --out hasil\\lama_input4.json
  python tools\\replay_harness.py --video input3.mp4 --model best_ft1.onnx --out hasil\\ft_input3.json --frames-every 5

--code-root = folder yang berisi paket `backend` (default: root project ini). Untuk
membandingkan dengan versi lama, salin folder backend lama ke folder lain dan
tunjuk folder induknya. Model, imgsz, tracker, dan tick step mengikuti
environment variable seperti backend (default sama dengan start_minipc.bat).
Hentikan backend yang sedang berjalan dulu supaya CPU tidak terbagi.
"""
import argparse, json, math, os, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description="Rekam alert per tick dari VideoProcessor asli.")
    ap.add_argument("--video", required=True, help="File video (relatif ke root project)")
    ap.add_argument("--out", required=True, help="File JSON hasil")
    ap.add_argument("--code-root", default=str(ROOT), help="Folder induk paket `backend` (default: project ini)")
    ap.add_argument("--model", default=os.environ.get("PARKING_VEHICLE_MODEL", "best.onnx"),
                    help="Model kendaraan (default best.onnx, seperti start_minipc.bat)")
    ap.add_argument("--tick-step", default=os.environ.get("PARKING_TICK_STEP", "2"),
                    help="PARKING_TICK_STEP (default 2, seperti start_minipc.bat)")
    ap.add_argument("--frames-every", type=int, default=0,
                    help="Simpan frame hasil backend (JPEG) tiap N tick di sebelah file JSON; 0 = tidak")
    ap.add_argument("--max-ticks", type=int, default=0, help="Berhenti setelah N tick (0 = satu putaran video)")
    args = ap.parse_args()

    os.chdir(ROOT)                                   # path model/video relatif ke root project
    os.environ.update({"ENABLE_TTS": "false", "YOLO_OFFLINE": "true",
                       "PARKING_VEHICLE_MODEL": args.model, "PARKING_TICK_STEP": str(args.tick_step)})
    sys.path.insert(0, str(Path(args.code_root).resolve()))

    import cv2
    from backend.shared import SharedState
    from backend.processor import VideoProcessor

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {args.video}")
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    n_ticks = args.max_ticks or math.ceil(dur / max(1, int(args.tick_step)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    class RecShared(SharedState):
        def __init__(self):
            super().__init__()
            self.rec, self.done, self._jpeg = [], threading.Event(), None

        def set_frame(self, jpeg):
            self._jpeg = jpeg
            super().set_frame(jpeg)

        def set_proc_tick(self, tick, tick_ms):
            super().set_proc_tick(tick, tick_ms)
            self.rec.append({"tick": tick, "tick_ms": tick_ms, "alerts": [dict(a) for a in self.get_alerts()]})
            if args.frames_every and tick % args.frames_every == 0 and self._jpeg:
                (out.parent / f"{out.stem}_tick{tick:03d}.jpg").write_bytes(self._jpeg)
            if tick >= n_ticks:
                self.done.set()

    shared = RecShared()
    proc = VideoProcessor(shared)
    th = threading.Thread(target=proc.run, daemon=True)
    th.start()
    shared.set_source({"type": "video", "path": args.video}, "auto")
    t0 = time.time()
    shared.done.wait(timeout=n_ticks * 6 + 120)
    proc.stop()
    th.join(timeout=10)
    json.dump({"video": args.video, "code_root": args.code_root, "model": args.model, "tick_step": args.tick_step,
               "n_ticks": n_ticks, "detik": round(time.time() - t0, 1), "ticks": shared.rec},
              open(out, "w", encoding="utf-8"), indent=0)
    lids = {a["lid"] for r in shared.rec for a in r["alerts"]}
    print(f"{args.video}: {len(shared.rec)} tick, {len(lids)} LID, {round(time.time() - t0)} s -> {out}")


if __name__ == "__main__":
    main()
