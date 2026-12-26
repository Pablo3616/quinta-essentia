#!/usr/bin/env python3
# Dispatch 001, appendix: the runner of the task test (HumanEval + GSM8K, full-precision and low-precision experts).
# Paths are set by the QA_* variables; put HumanEval.jsonl.gz and gsm8k_test.jsonl (from the OpenAI repositories) in QA_DIR/data.
# usage: run_tasks.py gate | run_tasks.py smoke | run_tasks.py run      (resumable: finished tasks are skipped)
import gzip, json, os, re, subprocess, sys, time, urllib.request
H = os.path.expanduser("~"); B = os.environ.get("QA_DIR", H + "/bench-openset-scripts/d001alg"); DATA = B + "/data"
BIN = os.environ.get("QA_BIN", H + "/q4eng/etrace/llama-server"); D = os.environ.get("QA_MODELS", H + "/llama.cpp/models/qwen4"); URL = "http://127.0.0.1:9961"
SMOKE = sys.argv[1] == "smoke"; OUT = B + ("/smoke" if SMOKE else "/qa"); os.makedirs(OUT, exist_ok=True)
ARMS = {"full": "export LLAMA_XC_CLS=584:2,712:2,848:1; ",
        "low": f"export LLAMA_XC_CLS=232:293,344:883,448:1099,584:3734,712:3779,848:2050 LLAMA_XC_Q2={D}/Qwen4-35B-A3B-xq-impe.q2; "}
he = [json.loads(l) for l in gzip.open(DATA + "/HumanEval.jsonl.gz", "rt")]
gsm = [json.loads(l) for l in open(DATA + "/gsm8k_test.jsonl")][:200]

def run_py(code):  # model-written code runs with no network and no home directory
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv", "prlimit", "--as=2000000000", "python3", "-I", "-"]
    try: return subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=15).returncode == 0
    except subprocess.TimeoutExpired: return False

def grade_he(t, code): return run_py(t["prompt"] + "    pass\n\n" + code + "\n\n" + t["test"] + f"\ncheck({t['entry_point']})\n")
def grade_gsm(t, text):
    nums = re.findall(r"Answer:\**\s*\$?(-?[\d,]*\.?\d+)", text) or re.findall(r"-?\d[\d,]*\.?\d*", text)
    return bool(nums) and float(nums[-1].replace(",", "").rstrip(".")) == float(t["answer"].split("####")[1].strip().replace(",", ""))

def ask(kind, t):
    if kind == "he":
        q = "Complete this Python function. Reply with one Python code block containing the whole function, including its signature and any imports.\n\n```python\n" + t["prompt"] + "```"; mx = 768
    else:
        q = t["question"] + "\n\nSolve the problem. Reason briefly, then end with a line 'Answer: <number>'."; mx = 512
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": q}], "max_tokens": mx,
        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}).encode(), {"Content-Type": "application/json"}), timeout=3600))
    text = r["choices"][0]["message"].get("content") or ""
    if kind == "he":
        blocks = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", text, re.S)
        ok = grade_he(t, max(blocks, key=len) if blocks else text)
    else: ok = grade_gsm(t, text)
    tm = r["timings"]
    return {"ok": ok, "finish": r["choices"][0]["finish_reason"], "prompt_n": tm["prompt_n"], "n": tm["predicted_n"], "tg_tps": tm["predicted_per_second"],
            "s": (tm["prompt_ms"] + tm["predicted_ms"]) / 1000, "text": text}

def server(arm):
    unit = "d001qa-" + arm
    env = ("set -a; . " + os.environ.get("QA_ENV", "~/qwen4.env") + "; set +a; unset LLAMA_PIN_FILE LLAMA_VOCAB_KEEP LLAMA_EXPERT_TRACE LLAMA_XC_Q2 LLAMA_XC_CLS; "
           f"export LLAMA_XCN=0 LLAMA_XC_PREDK=0 LLAMA_XC_MB=7300 LLAMA_EXPERT_TRACE={OUT}/{arm}.trace; " + ARMS[arm])
    cmd = env + (f"exec {BIN} -m {D}/Qwen4-35B-A3B-UD-Q4_K_XL-q6d-00001-of-00002.gguf --ple {D}/Qwen4-35B-A3B-engram-Q5_1.gguf --load-mode mmap --lazy-mode on "
                 f"{os.environ.get("QA_DEV", "-ngl 0 -dev none")} -c 8192 --jinja --parallel 1 --host 127.0.0.1 --port 9961 -t 4 {os.environ.get("QA_PIN", "-C 0x55 --cpu-strict 1")} --no-repack -ctk q8_0 -ctv q8_0 >> {OUT}/{arm}.server.log 2>&1")
    open(f"{OUT}/{arm}.trace.on", "w").close()
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    subprocess.run(["systemd-run", "--user", "--unit=" + unit, "-p", "MemoryMax=12G", "-p", "MemorySwapMax=0", "bash", "-c", cmd], check=True, capture_output=True)
    for _ in range(900):
        try: urllib.request.urlopen(URL + "/health", timeout=2); return unit
        except Exception: time.sleep(1)
        assert subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode in (0, 3), "server died"
    raise RuntimeError("server did not start")

if sys.argv[1] == "gate":
    print("canonical solutions passing:", sum(grade_he(t, t["prompt"] + t["canonical_solution"]) for t in he), "of", len(he))
    print("broken solution passes:", sum(grade_he(t, t["prompt"] + "    return None\n") for t in he[:20]), "of 20")
    sys.exit()
res = OUT + "/results.jsonl"
done = {(x["set"], x["arm"], x["i"]) for x in map(json.loads, open(res))} if os.path.exists(res) else set()
for kind, tasks in (("he", he), ("gsm", gsm)):
    for arm in ARMS:
        if kind not in os.environ.get("SETS", "he,gsm").split(","): continue
        todo = [i for i in range(2 if SMOKE else len(tasks)) if (kind, arm, i) not in done]
        if not todo: continue
        unit = server(arm)
        try:
            for i in todo:
                x = {"set": kind, "arm": arm, "i": i, **ask(kind, tasks[i])}
                open(res, "a").write(json.dumps(x) + "\n")
                print(kind, arm, i, "ok" if x["ok"] else "FAIL", x["finish"], "n %d %.1f t/s %.0f s" % (x["n"], x["tg_tps"], x["s"]), flush=True)
        finally:
            subprocess.run(["systemctl", "--user", "stop", unit]); time.sleep(10)
print("DONE", flush=True)
