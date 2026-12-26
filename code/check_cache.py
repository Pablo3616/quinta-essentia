#!/usr/bin/env python3
"""Dispatch 001, appendix: hit rate of 12 cache rules (libCacheSim) on the published expert sequences.
usage: pip install libcachesim numpy; python3 check_cache.py [site folder or URL] [cache sizes in GB ...]"""
import gzip, json, os, sys, time, urllib.request, libcachesim as lcs, numpy as np
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/api/sequences/{name}").read()
    return open(f"{BASE}/api/sequences/{name}", "rb").read()
index = json.loads(read("index.json"))
ids = np.concatenate([(np.frombuffer(gzip.decompress(read(r['file'])), np.uint8).reshape(-1, 40, 8) + np.arange(40)[None, :, None] * 256).ravel() for r in index["records"]]).astype(np.uint64)
n = len(ids); order = np.argsort(ids, kind="stable"); nxt = np.full(n, -1, np.int64)
same = ids[order[1:]] == ids[order[:-1]]; nxt[order[:-1][same]] = order[1:][same] + 1
rec = np.empty(n, dtype=[("t", "<u4"), ("id", "<u8"), ("size", "<u4"), ("next", "<i8")])
rec["t"] = np.arange(n) // 320; rec["id"] = ids; rec["size"] = 1; rec["next"] = nxt; rec.tofile("trace.oracleGeneral")
print("requests", n, flush=True)
POL = ["Belady", "LRU", "FIFO", "Random", "Clock", "LFU", "ARC", "TwoQ", "LIRS", "S3FIFO", "Sieve", "WTinyLFU"]
GB = [float(x) for x in sys.argv[2:]] or [1, 2, 4, 7, 10, 14]
res = {}
for gb in GB:
    cap = int(gb * 1e9 / index["bytes_per_expert"])
    for p in POL:
        t = time.time()
        miss = getattr(lcs, p)(cache_size=cap).process_trace(lcs.TraceReader(trace="trace.oracleGeneral", trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE))[0]
        res.setdefault(p, {})[f"{gb:g}"] = round(100 * (1 - miss), 2)
        print(f"{gb:g} GB {cap} {p:9s} hits {100*(1-miss):.2f}%  ({time.time()-t:.0f}s)", flush=True)
        json.dump(res, open("cache_sim.json", "w"))
os.remove("trace.oracleGeneral"); print("DONE", flush=True)
