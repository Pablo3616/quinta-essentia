#!/usr/bin/env python3
"""Dispatch 001: 95% bootstrap intervals (resampling prompts) for the cache hit rates, specialists and correlations.
usage: python3 intervals.py [site folder or URL]   (needs numpy)"""
import collections, gzip, json, random, sys, urllib.request
import numpy as np
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
def read(name):
    if BASE.startswith("http"): return urllib.request.urlopen(f"{BASE}/{name}").read()
    return open(f"{BASE}/{name}", "rb").read()
idx = json.loads(read("api/sequences/index.json"))
def seq(r): return np.frombuffer(gzip.decompress(read("api/sequences/" + r["file"])), dtype=np.uint8).reshape(-1, 40, 8).astype(np.int32) + (np.arange(40) * 256)[None, :, None]
R = random.Random(1)
CATS = idx["categories"]
recs = [(i, (r["category"], r["prompt"].strip()), [(1, t) for t in seq(r).reshape(r["tokens"], -1).tolist()]) for i, r in enumerate(idx["records"])]
prompts = sorted({r[1] for r in recs}); cat = {p: CATS.index(p[0]) for p in prompts}
esize = idx["bytes_per_expert"]
cnt = {p: np.zeros(10240) for p in prompts}; tok = collections.Counter()
for _, p, gs in recs:
    for n, ks in gs: cnt[p] += np.bincount(ks, minlength=10240); tok[p] += 1
q = lambda v: "%.1f..%.1f" % tuple(np.percentile(v, [2.5, 97.5]))

def lru(rs, cap, prefill):
    c = collections.OrderedDict(); per = []
    for _, p, gs in rs:
        h = t = 0
        for n, ks in gs:
            if n != 1 and not prefill: continue
            for k in ks:
                found = k in c
                if found: c.move_to_end(k)
                else:
                    c[k] = None
                    if len(c) > cap: c.popitem(last=False)
                if n == 1: t += 1; h += found
        per.append((p, h, t))
    return per
rate = lambda per: 100 * sum(x[1] for x in per) / sum(x[2] for x in per)
def boot(per, B=2000):
    g = collections.defaultdict(lambda: [0, 0])
    for p, h, t in per: g[p][0] += h; g[p][1] += t
    a = np.array([g[p] for p in sorted(g)]); rng = np.random.default_rng(1)
    i = rng.integers(0, len(a), (B, len(a))); return 100 * a[i, 0].sum(1) / a[i, 1].sum(1)
first = []; seen = set()
for r in recs:
    if r[1] not in seen: first.append(r); seen.add(r[1])
print("answers %d, unique prompts %d" % (len(recs), len(prompts)))
for gb in (4, 7, 10):
    cap = int(gb * 1e9 / esize)
    base = lru(recs, cap, False); uni = lru(first, cap, False)
    print("LRU %2d GB: %.1f%% [%s] | one answer per prompt %.1f%% [%s]" % (gb, rate(base), q(boot(base)), rate(uni), q(boot(uni))), flush=True)

# specialists: split halves, then resample prompts inside each half (no prompt on both sides)
def shares(ws):
    """ws: (4, n_prompts) weights"""
    return (ws @ M) / np.maximum(ws @ T, 1)[:, None]
M = np.array([cnt[p] for p in prompts]); T = np.array([tok[p] for p in prompts], float)
def spec(sh, c): return (sh[c] >= 0.10) & (sh[c] > 3 * np.delete(sh, c, 0).max(0))
def split(cats, rs, resample):
    A = np.zeros((4, len(prompts))); B = A.copy()
    for c in range(4):
        ps = [i for i, p in enumerate(prompts) if cats[p] == c]; rs.shuffle(ps)
        for W, half in ((A, ps[0::2]), (B, ps[1::2])):
            for i in (rs.choices(half, k=len(half)) if resample else half): W[c, i] += 1
    sa, sb = shares(A), shares(B); found = held = 0
    for c in range(4):
        m = spec(sa, c); ok = m & (sb[c] >= 0.05) & (sb[c] > 2 * np.delete(sb, c, 0).max(0)); found += m.sum(); held += ok.sum()
    return 100 * held / max(found, 1)
lab = list(cat.values()); random.Random(7).shuffle(lab); fake = dict(zip(prompts, lab))
for name, c in (("real", cat), ("shuffled", fake)):
    pt = [split(c, random.Random(s), False) for s in range(200)]
    bs = [split(c, random.Random(1000 + s), True) for s in range(2000)]
    print("specialists held, %s labels: %.0f%% (200 splits) | with resampled prompts [%s], median %.0f%%" % (name, np.mean(pt), q(bs), np.median(bs)), flush=True)

# category correlations and 87%
by = [[i for i, p in enumerate(prompts) if cat[p] == c] for c in range(4)]
rng = np.random.default_rng(1)
def sh4(sel): return np.array([M[s].sum(0) / T[s].sum() for s in sel])
cc = lambda s, a, b: np.corrcoef(s[a], s[b])[0, 1]
boots = [sh4([rng.choice(b, len(b)) for b in by]) for _ in range(2000)]
for a, b, n in ((1, 0, "code vs facts"), (0, 2, "facts vs pairs")):
    print("corr %s: %.2f [%.2f..%.2f]" % (n, cc(sh4(by), a, b), *np.percentile([cc(s, a, b) for s in boots], [2.5, 97.5])))
nv = {}; nt = {}
for r in json.loads(gzip.decompress(read("check40/data.json.gz"))):
    ks = [int(l) * 256 + e for n, L in r["graphs"] if n == 1 for l, v in L.items() for e, _ in v]
    nv[r["id"]] = np.bincount(ks, minlength=10240); nt[r["id"]] = sum(1 for n, L in r["graphs"] if n == 1)
code = sorted(i for i in nv if i.startswith("code")); hist = sorted(i for i in nv if i.startswith("hist"))
m = spec(sh4(by), 1)
def passed(cs, hs):
    c = sum(nv[i] for i in cs) / sum(nt[i] for i in cs); h = sum(nv[i] for i in hs) / sum(nt[i] for i in hs)
    return 100 * (m & (c >= 0.05) & (c > 2 * h)).sum() / m.sum()
print("old code specialists on new code: %.0f%% of %d [%s] over new prompts" % (passed(code, hist), m.sum(),
    q([passed(R.choices(code, k=len(code)), R.choices(hist, k=len(hist))) for _ in range(2000)])))
# both sides resampled (old prompts pick the specialists too)
v = []
for _ in range(2000):
    s = sh4([rng.choice(b, len(b)) for b in by]); m = spec(s, 1)
    v.append(passed(R.choices(code, k=len(code)), R.choices(hist, k=len(hist))))
print("   same, old prompts resampled too: [%s]" % q(v))
# h40 correlation gaps, resampling tasks / topics
def gap(ids, key, hi, lo):
    C = np.corrcoef(np.array([nv[i] / nt[i] for i in ids])); parts = [i.split("-") for i in ids]
    keys = sorted({p[2] for p in parts}); obs = {}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            k = key(parts[i], parts[j])
            if k in (hi, lo): obs.setdefault(k, []).append((parts[i][2], parts[j][2], C[i, j]))
    out = []
    for b in range(2001):
        w = collections.Counter(keys if b == 0 else R.choices(keys, k=len(keys)))
        def mean(k):
            ww = [(w[a] if a == c else w[a] * w[c], x) for a, c, x in obs[k]]; return sum(a * x for a, x in ww) / max(sum(a for a, _ in ww), 1e-9)
        out.append(mean(hi) - mean(lo))
    return "%.2f [%.2f..%.2f]" % (out[0], *np.percentile(out[1:], [2.5, 97.5]))
ck = lambda a, b: "task" if a[2] == b[2] and a[1] != b[1] else "lang" if a[2] != b[2] and a[1] == b[1] else ""
hk = lambda a, b: "country_lang" if a[2][:2] != b[2][:2] and a[1] == b[1] else "question" if a[2] == b[2] else ""
print("code: same task other language minus other task same language:", gap(code, ck, "task", "lang"))
print("history: same language other country minus same question other language:", gap(hist, hk, "country_lang", "question"))
