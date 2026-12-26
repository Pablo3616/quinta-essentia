#!/usr/bin/env python3
"""Dispatch 001: what waiting for the SSD costs. Each token: [ms for the token, ms waiting for expert reads, experts read from disk].
usage: python3 check_io.py [site folder or URL]   (needs numpy)"""
import gzip, json, sys, urllib.request
import numpy as np
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/{name}").read()
    return open(f"{BASE}/{name}", "rb").read()
a = np.array([t for r in json.loads(gzip.decompress(read("check-io/data.json.gz"))) for t in r["tokens"]])
T, W, D = a[:, 0], a[:, 1], a[:, 2]
print("tokens %d | ms per token, median %.0f | waiting %.0f%% of the time | disk experts per token %.1f | %.2f ms per disk expert" % (len(a), np.median(T), 100 * W.sum() / T.sum(), D.mean(), np.polyfit(D, W, 1)[0]))
q = np.percentile(D, [0, 20, 40, 60, 80, 100])
for lo, hi in zip(q, q[1:]):
    m = (D >= lo) & (D <= hi); print("  disk experts %3d..%3d: median token %.0f ms, waiting %.0f ms" % (lo, hi, np.median(T[m]), np.median(W[m])))
