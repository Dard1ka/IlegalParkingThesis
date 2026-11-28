"""
tools/compare_runs.py
─────────────────────────────────────────────────────────────────
Bandingkan dua rekaman tools/replay_harness.py (mis. sebelum vs sesudah
perubahan logika atau model) untuk satu video.

  python tools\\compare_runs.py hasil\\lama_input4.json hasil\\baru_input4.json --parked LID-01 LID-02 LID-03

Untuk tiap LID dicetak: tick pertama berstatus peringatan / pelanggaran / aman,
status terberat, durasi maksimum, dan urutan warna. --parked = LID kendaraan yang
benar-benar parkir pada rekaman LAMA; untuk LID itu dicek apakah waktu
peringatan/pelanggaran/aman dan durasi maksimumnya sama persis. Exit code 1
kalau ada yang berbeda. Catatan: nomor LID bisa bergeser kalau jumlah record
berubah; LID kendaraan yang parkir sejak awal video biasanya tetap.
"""
import argparse, json, sys

ORDER = {"monitoring": 0, "safe": 1, "warning": 2, "violation": 3}


def summarize(path):
    d = json.load(open(path, encoding="utf-8"))
    lids = {}
    for r in d["ticks"]:
        for a in r["alerts"]:
            L = lids.setdefault(a["lid"], {"type": a["type"], "first": r["tick"], "last": r["tick"], "warn": None,
                                           "viol": None, "safe": None, "worst": "monitoring", "maxdur": 0, "colors": []})
            L["last"] = r["tick"]
            L["maxdur"] = max(L["maxdur"], a["duration"])
            for key, st in (("warn", "warning"), ("viol", "violation"), ("safe", "safe")):
                if a["status"] == st and L[key] is None:
                    L[key] = r["tick"]
            if ORDER.get(a["status"], 0) > ORDER.get(L["worst"], 0):
                L["worst"] = a["status"]
            if not L["colors"] or L["colors"][-1] != a["color"]:
                L["colors"].append(a["color"])
    return d, lids


def main():
    ap = argparse.ArgumentParser(description="Bandingkan dua rekaman replay_harness.")
    ap.add_argument("old"); ap.add_argument("new")
    ap.add_argument("--parked", nargs="*", default=[], help="LID kendaraan parkir pada rekaman lama")
    a = ap.parse_args()
    od, o = summarize(a.old)
    nd, n = summarize(a.new)
    print(f"{od['video']}: LID {len(o)} -> {len(n)}  (tick {len(od['ticks'])} / {len(nd['ticks'])})")
    ok = True
    for lid in a.parked:
        x, y = o.get(lid), n.get(lid)
        if x is None or y is None:
            print(f"  !! {lid} tidak ada di {'lama' if x is None else 'baru'}"); ok = False; continue
        same = all(x[k] == y[k] for k in ("warn", "viol", "safe", "worst", "maxdur"))
        ok &= same
        print(f"  {'OK' if same else '!!'} {lid} {x['type']:<10} peringatan tick {x['warn']}->{y['warn']} "
              f"pelanggaran {x['viol']}->{y['viol']} aman {x['safe']}->{y['safe']} durasi maks {x['maxdur']}->{y['maxdur']} "
              f"warna {x['colors']}->{y['colors']}")
    print("  semua LID rekaman baru:")
    for lid, y in n.items():
        print(f"    {lid} {y['type']:<10} tick {y['first']}-{y['last']} terberat {y['worst']:<10} "
              f"durasi maks {y['maxdur']:>3} warna {y['colors']}")
    if a.parked:
        print("KESIMPULAN:", "kendaraan parkir SAMA" if ok else "ADA PERBEDAAN pada kendaraan parkir")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
