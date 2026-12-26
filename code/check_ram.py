#!/usr/bin/env python3
"""Dispatch 001, appendix: stock mmap loading against the expert cache under one memory limit.
usage: python3 check_ram.py [site folder or URL]"""
import gzip, json, statistics as st, sys, urllib.request
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/{name}").read()
    return open(f"{BASE}/{name}", "rb").read()
runs = json.loads(gzip.decompress(read("check-ram/data.json.gz")))
for lim in (8, 10, 12):
    for mode in ("mmap", "lru"):
        rs = [r for r in runs if r["limit_gib"] == lim and r["mode"] == mode]
        wall = st.median(sum(p["wall_s"] for p in r["prompts"]) for r in rs)
        disk = st.median(sum(p["read_gb"] for p in r["prompts"]) for r in rs)
        tg = [st.median(r["prompts"][i]["tg_tps"] for r in rs) for i in range(3)]
        every = [p for r in rs for p in r["prompts"]]
        print("%2d GB %-4s | three prompts %3.0f s | tok/s %s | prompt tok/s %.1f | disk %3.0f GB | ready after %2.0f s | peak %.1f GB | Mcyc/token %.0f" % (
            lim, mode, wall, " ".join("%.1f" % v for v in tg), st.median(p["pp_tps"] for p in every), disk,
            st.median(r["load_s"] for r in rs), st.median(r["mem_peak_gb"] for r in rs) * 1e9 / 2**30, st.median(p["mcyc_per_tok"] for p in every)))
