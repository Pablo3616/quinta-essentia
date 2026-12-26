#!/usr/bin/env python3
"""Recompute the numbers of Quinta Essentia dispatch 001 from the published expert sequences. Needs numpy.
usage: python3 reproduce.py [folder-or-URL with index.json and *.bin.gz]"""
import collections, gzip, json, random, sys, urllib.request
import numpy as np

SRC = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia/api/sequences").rstrip("/")
def read(name):
    if SRC.startswith("http"): return urllib.request.urlopen(f"{SRC}/{name}").read()
    return open(f"{SRC}/{name}", "rb").read()

index = json.loads(read("index.json"))
CATS = index["categories"]
recs = []  # (category, prompt, ids[tokens, 320]) in recording order; id = layer * 256 + expert
for r in index["records"]:
    a = np.frombuffer(gzip.decompress(read(r["file"])), dtype=np.uint8).reshape(-1, 40, 8)
    recs.append((r["category"], r["prompt"].strip(), (a + np.arange(40)[None, :, None] * 256).reshape(len(a), 320)))
prompts = sorted({(c, p) for c, p, _ in recs})
cat_of = {p: CATS.index(p[0]) for p in prompts}
print("answers", len(recs), "tokens", sum(len(a) for *_, a in recs))

def shares(assign):
    cnt = np.zeros((4, 10240)); tok = np.zeros(4)
    for c, p, a in recs:
        if (c, p) in assign:
            k = assign[c, p]; cnt[k] += np.bincount(a.ravel(), minlength=10240); tok[k] += len(a)
    return cnt / np.maximum(tok, 1)[:, None], cnt, tok

sh, cnt, tok = shares(cat_of)
allsh = (cnt.sum(0) / tok.sum()).reshape(40, 256)
s = np.sort(allsh, axis=1)[:, ::-1]
print("never used experts", int((allsh == 0).sum()), "| calls taken by top 8 / 64 per layer: %.0f%% / %.0f%%" % tuple(100 * s[:, :k].sum() / s.sum() for k in (8, 64)))
print("correlation between categories", CATS, np.round(np.corrcoef(sh), 2).tolist())

def split_test(cats):
    rng = random.Random(1); found = held = 0
    for _ in range(20):
        A, B = {}, {}
        for c in range(4):
            ps = [p for p in prompts if cats[p] == c]; rng.shuffle(ps)
            for i, p in enumerate(ps): (A if i % 2 == 0 else B)[p] = c
        sa, sb = shares(A)[0], shares(B)[0]
        for c in range(4):
            m = (sa[c] >= 0.10) & (sa[c] > 3 * np.delete(sa, c, 0).max(0))
            found += m.sum(); held += (m & (sb[c] >= 0.05) & (sb[c] > 2 * np.delete(sb, c, 0).max(0))).sum()
    return 100 * held / found

labels = list(cat_of.values()); random.Random(7).shuffle(labels)
print("specialists that hold: %.0f%% | with shuffled labels: %.0f%%" % (split_test(cat_of), split_test(dict(zip(prompts, labels)))))

esize = index["bytes_per_expert"]
stream = [t for *_, a in recs for t in a.tolist()]
def lru(cap):
    c = collections.OrderedDict(); miss = n = 0
    for tok in stream:
        for k in tok:
            n += 1
            if k in c: c.move_to_end(k)
            else:
                miss += 1; c[k] = None
                if len(c) > cap: c.popitem(last=False)
    return 1 - miss / n
half = set(prompts[::2])
cA = sum(np.bincount(a.ravel(), minlength=10240) for c, p, a in recs if (c, p) in half)
cB = sum(np.bincount(a.ravel(), minlength=10240) for c, p, a in recs if (c, p) not in half)
order = np.argsort(-cA)
for gb in (1, 2, 4, 7, 10, 14):
    cap = int(gb * 1e9 / esize); h = lru(cap)
    print("cache %2d GB: LRU %.1f%% hits, %.0f MB/token from disk | fixed popular set %.1f%%" % (gb, 100 * h, (1 - h) * 320 * esize / 1e6, 100 * cB[order[:cap]].sum() / cB.sum()), flush=True)
