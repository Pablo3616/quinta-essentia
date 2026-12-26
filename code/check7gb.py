#!/usr/bin/env python3
"""Step 3: real engine with a 7.3 GB cache (PC) vs LRU simulation at the same number of experts.
usage: python3 check7gb.py [site folder or URL]   (needs numpy)"""
import collections, gzip, json, sys, urllib.request
import numpy as np
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/{name}").read()
    return open(f"{BASE}/{name}", "rb").read()
data = json.loads(gzip.decompress(read("check7gb/data.json.gz")))
for KEY in "AB":
    print("--- run", KEY)
    runs = sorted(data[KEY], key=lambda r: r["ts"])
    def lru(cap):
        c = collections.OrderedDict(); per = []
        for r in runs:
            h = n = 0
            for bs, L in r["graphs"]:
                for l in range(40):
                    for e, _ in L.get(str(l), []):
                        k = l * 256 + e; found = k in c
                        if found: c.move_to_end(k)
                        else:
                            c[k] = None
                            if len(c) > cap: c.popitem(last=False)
                        if bs == 1: n += 1; h += found
            per.append((h, n))
        return np.array(per)
    tiers = [[x[1] for bs, L in r["graphs"] if bs == 1 for v in L.values() for x in v] for r in runs]
    eng = np.array([(t.count("R") + t.count("q"), len(t)) for t in tiers])
    all_t = [x for t in tiers for x in t]
    print("tier shares %:", {k: round(100 * all_t.count(k) / len(all_t), 1) for k in sorted(set(all_t))}, "(R/q = RAM full/low-quant, D/Q = disk)")
    i = np.random.default_rng(1).integers(0, len(runs), (2000, len(runs)))
    rate = lambda a: "%.1f%% [%.1f..%.1f]" % (100 * a[:, 0].sum() / a[:, 1].sum(), *np.percentile(100 * a[i, 0].sum(1) / a[i, 1].sum(1), [2.5, 97.5]))
    print("engine:", rate(eng))
    for cap in (2938, 3266):
        s = lru(cap)
        print("sim %d experts: %s | per answer |engine-sim| mean %.2f max %.2f pts" % (cap, rate(s), 100 * np.mean(np.abs(eng[:, 0] / eng[:, 1] - s[:, 0] / s[:, 1])), 100 * np.max(np.abs(eng[:, 0] / eng[:, 1] - s[:, 0] / s[:, 1]))))
