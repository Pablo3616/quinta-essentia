#!/usr/bin/env python3
"""Dispatch 001, third test: specialists from the 93 original answers, scored on 96 new prompts and 24 code prompts.
usage: python3 check100.py [site folder or URL]   (needs numpy)"""
import collections, gzip, json, random, sys, urllib.request
import numpy as np
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/{name}").read()
    return open(f"{BASE}/{name}", "rb").read()
idx = json.loads(read("api/sequences/index.json"))
def seq(r): return np.frombuffer(gzip.decompress(read("api/sequences/" + r["file"])), dtype=np.uint8).reshape(-1, 40, 8).astype(np.int32) + (np.arange(40) * 256)[None, :, None]
old = np.zeros((4, 10240)); ot = np.zeros(4)
for r in idx["records"]:
    a = seq(r); k = idx["categories"].index(r["category"]); old[k] += np.bincount(a.ravel(), minlength=10240); ot[k] += len(a)
old /= ot[:, None]
new = {}
for r in json.loads(gzip.decompress(read("check100/data.json.gz"))):
    v = np.zeros(10240)
    for k, n in r["counts"].items(): v[int(k)] = n
    new[r["id"]] = (v, r["tokens"])
NAMES = ("facts", "code", "pairs", "multilingual"); PRE = ("fact-", "code-", "pair-", "multi-")
ids = [sorted(i for i in new if i.startswith(p)) for p in PRE]
print("new prompts per category", dict(zip(NAMES, map(len, ids))), "generated tokens", [sum(new[i][1] for i in g) for g in ids])
share = lambda g: sum(new[i][0] for i in g) / sum(new[i][1] for i in g)
def test(groups):
    s = np.array([share(g) for g in groups])
    return [(s[c] >= 0.05) & (s[c] > 2 * np.delete(s, c, 0).max(0)) for c in range(4)]
spec = [(old[c] >= 0.10) & (old[c] > 3 * np.delete(old, c, 0).max(0)) for c in range(4)]
ok = test(ids); R = random.Random(1)
boots = [test([R.choices(g, k=len(g)) for g in ids]) for _ in range(2000)]
for c, name in enumerate(NAMES):
    m = spec[c]; p = 100 * (m & ok[c]).sum() / m.sum(); ci = np.percentile([100 * (m & b[c]).sum() / m.sum() for b in boots], [2.5, 97.5])
    base = 100 * ok[c].mean()
    print("%-12s specialists %3d | pass %3d = %.0f%% [%.0f..%.0f] | base rate %.1f%%" % (name, m.sum(), (m & ok[c]).sum(), p, *ci, base))
langs = sorted({i.split("-")[1] for i in ids[3]})
for l in langs:
    s = share([i for i in ids[3] if i.split("-")[1] == l])
    print("  multilingual specialists used in >=5%% of tokens, %s: %d/%d" % (l, (spec[3] & (s >= 0.05)).sum(), spec[3].sum()))
