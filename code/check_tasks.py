#!/usr/bin/env python3
"""Dispatch 001, appendix: full-precision experts against low-precision copies on HumanEval and GSM8K.
usage: python3 check_tasks.py [site folder or URL]"""
import gzip, json, math, sys, urllib.request
BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://pablo3616.github.io/quinta-essentia").rstrip("/")
name = "check-tasks/data.json.gz"
raw = urllib.request.urlopen(f"{BASE}/{name}").read() if BASE.startswith("http") else open(f"{BASE}/{name}", "rb").read()
rows = json.loads(gzip.decompress(raw))
for s in ("gsm", "he"):
    a, b = ({r["i"]: r for r in rows if r["set"] == s and r["mode"] == m} for m in ("full", "low"))
    only_a = sum(a[i]["ok"] and not b[i]["ok"] for i in a); only_b = sum(b[i]["ok"] and not a[i]["ok"] for i in a)
    n = only_a + only_b; p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)
    tps = [sum(r["tokens"] for r in d.values()) / sum(r["tokens"] / r["tok_per_s"] for r in d.values()) for d in (a, b)]
    print("%-3s passed %d and %d of %d | only full %d, only low %d, p %.2f | texts differ %d | tok/s %.1f and %.1f" % (
        s, sum(r["ok"] for r in a.values()), sum(r["ok"] for r in b.values()), len(a), only_a, only_b, p,
        sum(a[i]["text"] != b[i]["text"] for i in a), *tps))
