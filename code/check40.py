#!/usr/bin/env python3
"""Second test of Quinta Essentia dispatch 001: 40 new prompts, real engine vs simulated cache. Needs numpy.
usage: python3 check40.py [site folder or URL]"""
import collections, gzip, itertools, json, sys, urllib.request
import numpy as np
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/{name}").read()
    return open(f"{BASE}/{name}", "rb").read()
runs = json.loads(gzip.decompress(read("check40/data.json.gz")))
CAP = 4946 // 3  # engine: 4946 slots, three slices per expert

def lru_run(gen_only):
    c = collections.OrderedDict(); hit = n = 0; per = []
    for r in runs:
        h0, n0 = hit, n
        for bs, L in r["graphs"]:
            if gen_only and bs != 1: continue
            for l in range(40):
                for e, _ in L.get(str(l), []):
                    k = l * 256 + e; found = k in c
                    if found: c.move_to_end(k)
                    else:
                        c[k] = None
                        if len(c) > CAP: c.popitem(last=False)
                    if bs == 1: n += 1; hit += found
        per.append((hit - h0) / (n - n0))
    return hit / n, per
tiers = [[x[1] for bs, L in r["graphs"] if bs == 1 for v in L.values() for x in v] for r in runs]
meas = sum(t.count("R") for t in tiers) / sum(map(len, tiers)); mper = [t.count("R") / len(t) for t in tiers]
full, fper = lru_run(False); gen, _ = lru_run(True)
half = len(runs) // 2
print("cache: capacity %d experts | engine %.1f%% | sim with prompt tokens %.1f%% | sim generated only (article method) %.1f%%" % (CAP, 100 * meas, 100 * full, 100 * gen))
print("per answer |engine - sim| mean %.2f pts, max %.2f pts" % (100 * np.mean(np.abs(np.subtract(mper, fper))), 100 * np.max(np.abs(np.subtract(mper, fper)))))

cnt = {}; tok = {}
for r in runs:
    v = np.zeros(10240); n = 0
    for bs, L in r["graphs"]:
        if bs == 1:
            n += 1
            for l, xs in L.items():
                for e, _ in xs: v[int(l) * 256 + e] += 1
    cnt[r["id"]] = v; tok[r["id"]] = n
print("new prompts", len(runs), "generated tokens", sum(tok.values()))
share = lambda ids: sum(cnt[i] for i in ids) / sum(tok[i] for i in ids)
code = [i for i in cnt if i.startswith("code")]; hist = [i for i in cnt if i.startswith("hist")]

idx = json.loads(read("api/sequences/index.json")); old = np.zeros((4, 10240)); ot = np.zeros(4)
for r in idx["records"]:
    a = np.frombuffer(gzip.decompress(read("api/sequences/" + r["file"])), dtype=np.uint8).reshape(-1, 40, 8)
    k = idx["categories"].index(r["category"]); old[k] += np.bincount((a + np.arange(40)[None, :, None] * 256).ravel(), minlength=10240); ot[k] += len(a)
old /= ot[:, None]
new_c, new_h = share(code), share(hist)
ok = (new_c >= 0.05) & (new_c > 2 * new_h)
print("base rate: %.1f%% of all experts pass the hold test on new code" % (100 * ok.mean()))
for k, name in enumerate(("facts", "code", "pairs", "multilingual")):
    m = (old[k] >= 0.10) & (old[k] > 3 * np.delete(old, k, 0).max(0))
    print("old %s specialists: %d, pass on new code: %d (%.0f%%)" % (name, m.sum(), (m & ok).sum(), 100 * (m & ok).sum() / max(m.sum(), 1)))
    if name == "code":
        for lang in ("Python", "JavaScript", "Rust"):
            s = share([i for i in code if lang in i]); print("   in %s: %d/%d used in >=5%% of tokens" % (lang, (m & (s >= 0.05)).sum(), m.sum()))
print("L20 E95 share: new code %.1f%%, new history %.1f%%" % (100 * new_c[20 * 256 + 95], 100 * new_h[20 * 256 + 95]))

def corr(a, b): return float(np.corrcoef(cnt[a] / tok[a], cnt[b] / tok[b])[0, 1])
def groups(ids, keyf):
    g = collections.defaultdict(list)
    for a, b in itertools.combinations(ids, 2): g[keyf(a.split("-"), b.split("-"))].append(corr(a, b))
    return {k: (round(float(np.mean(v)), 3), len(v)) for k, v in sorted(g.items())}
print("code pairs (mean correlation, n):", groups(code, lambda a, b: ("same task" if a[2] == b[2] else "other task") + ", " + ("same language" if a[1] == b[1] else "other language")))
def hk(a, b):
    t = "same question" if a[2] == b[2] else ("other question, same country" if a[2][:2] == b[2][:2] else "other country")
    return t + ", " + ("same language" if a[1] == b[1] else "other language")
print("history pairs:", groups(hist, hk))
print("code vs history:", round(float(np.mean([corr(a, b) for a in code for b in hist])), 3))
