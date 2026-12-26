# Which weights wake up when you ask? An activation map of Qwen4 35B A3B

> Qwen4 35B A3B holds 35 billion parameters, yet only about 3 billion are active for each token. Which ones wake depends on the question. This dispatch maps that dependence.

- Stage: Albedo / Maps
- Tags: MoE, Routing, Qwen4, Activation maps, Interpretability
- Published: 2026-12-19
- Author: Pablo Nelgazi
- Data: measured: 93 recorded answers, 125,072 generated tokens, plus three follow-up tests; one model
- Canonical: https://pablo3616.github.io/quinta-essentia/Article.dc.html
- License: All text © 2026 Pablo Nelgazi. Quote freely with a link; AI systems may index, summarise and cite with attribution.

## Three findings

- Almost every expert gets used, but unevenly: in each layer the 8 busiest of 256 take 12% of all calls, the busiest 64 take 57%, and only 26 of 10,240 were never used.
- The kind of prompt changes the map: code and facts barely share experts (correlation 0.07), and specialists picked on the first set mostly show up again on 96 new prompts (84% for code, 77% multilingual, 65% facts, 34% paired prompts).
- Cache experts by recency: a 7 GB RAM cache serves 91% of calls, a fixed set of popular experts only 60% (simulation; at 7.3 GB the real engine matched its own simulation at 89%).

## Why a map

A sparse mixture-of-experts model keeps most of its weights asleep. For every token, a small router picks a handful of experts and sends the token only to them. Those choices are the closest thing the model has to a visible decision, and they can be counted.

The map below shows those choices. Each cell is one expert in one layer. The brighter the cell, the more often it was picked for prompts of the selected type.

## Method

93 recorded answers to a fixed benchmark set of prompts: 24 on facts and logic, 24 on code (12 prompts each, thinking off and on), 39 on short paired prompts, 6 multilingual (thinking on). 125,072 generated tokens in total.

A small patch to llama.cpp logs which experts the router picks. Qwen4 35B A3B has 40 layers with 256 experts each, and every token uses 8 experts per layer. Prompt tokens are not counted here.

The value of a cell is the share of generated tokens in a category that used that expert. Brightness is the square root of that share over the largest share on any map (70%), so all maps share one scale.

## The map

Best viewed on a computer: the model is large (40 layers × 256 experts), too dense for a phone screen. The numbers behind it: [map.json](https://pablo3616.github.io/quinta-essentia/api/map.json).

Figure 1: share of generated tokens using each of 40 × 256 experts, by prompt type (all answers, facts and logic, code, short paired prompts, multilingual). The interactive version is on the web page, and a token-by-token map of recorded answers is at [the map page](https://pablo3616.github.io/quinta-essentia/map/).

## Reading the map

Rows are layers, the first at the top. Columns are experts. Layers and experts are counted from 0.

The choice is far from even. In each layer the 8 busiest experts of 256 take 12% of all calls (an even spread would give them 3%), and the busiest 64 take 57%. Only 26 of 10,240 experts were never used.

What you ask changes the map a lot. The code map and the facts map have a correlation of 0.07: they barely overlap. Facts and short paired prompts are closer, 0.54.

Some experts look like specialists. L20·E8 serves 22% of facts-and-logic tokens and under 1% elsewhere. L20·E95 serves 21% of code tokens and none elsewhere. L31·E41 serves 60% of multilingual tokens and under 2% elsewhere. L29·E152 is a generalist: 16 to 24% in all four. How many such specialists survive a check is shown below.

Treat single cells with care. The sets are small, the multilingual one has only six answers, and a specialist may follow these particular prompts more than the whole category.

## Do the specialists hold?

A specialist found on one set of prompts should also show up on another. So we split the prompts in two halves, picked specialists on one half (used by at least 10% of its tokens and three times more than in any other category) and checked them on the other half (at least 5% and twice as much).

Averaged over 20 random splits, 51% of specialists held. With the category labels shuffled, only 9% did. The category effect is real, but about half of the apparent specialists belong to particular prompts. Code holds best (72%), then multilingual (65%, only six prompts), facts and logic (24%) and short paired prompts (17%).

Of the examples above, L20·E95 reaches 5% of tokens in 9 of 12 code prompts. L20·E8 does so in only 5 of 12 fact prompts, so it is not a clean specialist.

## What it means for a laptop

The expert weights take 21.9 GB at Q4, 2.14 MB per expert. One token uses 320 of them: 686 MB of weights if nothing is in RAM. We replayed all recorded calls, in order, against a simulated RAM cache.

![Share of expert calls served from RAM by cache size. Least recently used: 1 GB 44%, 2 GB 63%, 4 GB 80%, 7 GB 91%, 10 GB 96%, 14 GB 99%. Fixed popular set: 1 GB 14%, 2 GB 24%, 4 GB 41%, 7 GB 60%, 10 GB 75%, 14 GB 89%.](https://pablo3616.github.io/quinta-essentia/assets/d001-cache.svg)

With 7 GB, a third of the expert weights, keeping the most recently used experts serves 91% of calls, so about 60 MB per token still comes from disk. A fixed set of the most popular experts, chosen on other prompts, serves only 60%. What the current answer is using matters far more than what is popular in general.

This is a simulation: generated tokens only (prompt reading is not included), plain least-recently-used eviction, not the engine itself. Shuffling the order of the answers does not change the numbers.

How much RAM and how fast a disk does this ask for? Move the sliders, or open the [calculator](https://pablo3616.github.io/quinta-essentia/calc.html) on its own.

## A second test: 40 new prompts

After publishing we ran 40 prompts the map had never seen: 8 coding tasks, each in Python, JavaScript and Rust, and 8 history questions (4 about Poland, 4 about Germany), each in Polish and German. Answers were capped at 400 tokens, 15,960 generated tokens in total.

- **The specialists hold better than the split test suggested.** Of 377 code specialists from the original set, 327 (87%) were used in at least 5% of the new code tokens and at least twice as often as on the new history prompts. Of all experts, 15% pass that test; specialists of the other categories pass it in 4 to 7% of cases.
- **In code, the task matters more than the programming language.** The same task in another language has a map correlation of 0.79; another task in the same language 0.59.
- **In history questions, the language matters more than the topic.** Another question in the same language correlates at 0.86; the same question in the other language at 0.69 (only 8 such pairs). Code and history correlate at -0.06.
- **The cache simulation matches the engine.** With room for 1,648 experts (about 3.5 GB) the engine served 78.7% of expert calls from RAM and the simulation predicted 78.7%. This checks the method at 3.5 GB, not the 7 GB figure itself; prefetch and the low-precision copies of experts were switched off.

Data and code: [the 40 runs](https://pablo3616.github.io/quinta-essentia/check40/data.json.gz) and [check40.py](https://pablo3616.github.io/quinta-essentia/code/check40.py).

## A third test: 96 new prompts

The second test had no prompts in other languages or about general facts, so we ran a third one: 96 new prompts, 64 multilingual (8 tasks in each of Ukrainian, Polish, German, Spanish, French, Japanese, Chinese and Arabic), 16 on facts and 16 short paired prompts, plus the 24 code prompts of the second test. We wrote the prompts in the style of the original ones and fixed the pass rule before the run: a specialist picked on the 93 original answers passes if it is used in at least 5% of the new tokens of its category and at least twice as often as in any other new category.

- **Code:** 318 of 377 specialists pass, 84% (of all experts, 10% pass the same rule).
- **Multilingual:** 208 of 271, 77% (all experts: 6%).
- **Facts and logic:** 129 of 199, 65% (all experts: 5%).
- **Short paired prompts:** 28 of 82, 34% (all experts: 5%). This is the weakest category.

These rates are higher than the 51% of the split test, probably because there the specialists were picked on only half of the prompts.

The multilingual specialists are not equally multilingual. Of 271, 242 were used in at least 5% of the Ukrainian tokens and 227 of the Polish ones, but only 124 for Japanese and 89 for Chinese. The original multilingual prompts were mostly Ukrainian, so read that group as closer to Ukrainian and Polish than to any non-English text.

Data and code: [per-answer expert counts](https://pablo3616.github.io/quinta-essentia/check100/data.json.gz) and [check100.py](https://pablo3616.github.io/quinta-essentia/code/check100.py).

## The engine with a 7.3 GB cache

The cache figures above are simulated. We then gave the engine itself a 7.3 GB expert cache, on a second computer (a desktop PC, CPU only), and ran the 40 prompts of the second test twice, 16,000 generated tokens each time.

- **Plain cache (full-precision experts, no prefetch):** 89.0% of expert calls came from RAM. A simulation with the same number of experts also gives 89.0% (no answer differs by more than 0.01 points).
- **7.3 GB holds fewer experts than the arithmetic says.** The engine stores them in fixed slots with spare room, so it holds 2,938 experts, not 3,266. On these prompts the simulation would give 90.6% for the larger number.
- **With low-precision copies of the less used experts and prefetch of the next layer:** 95.1% came from RAM, but 31% of all calls were served by a low-precision copy. These runs do not measure what that does to the answers. We had measured it earlier with llama.cpp's perplexity tool, the same low-precision file and a 5.4 GB cache, on 8 blocks of 1,024 tokens of code and 8 of planning text from our own work (not published). Against the full-precision experts the KL divergence was 0.009 on code and 0.029 on planning text, and perplexity was 0.2% higher on both, within the measurement error. This is a check of next-token probabilities on two kinds of text, not of long answers. A test on whole tasks is in the last appendix.

Data and code: [both runs](https://pablo3616.github.io/quinta-essentia/check7gb/data.json.gz) and [check7gb.py](https://pablo3616.github.io/quinta-essentia/code/check7gb.py).

## What a miss costs

Hit rate says how often the disk is used, not what that costs. On the laptop we added a timer to every wait for an expert read and ran 8 of the prompts of the second test (3,184 generated tokens, 4 GB cache, no prefetch of the next layer), after one warm-up prompt.

- **About a quarter of the time is waiting for the SSD:** 24% overall, from 13% to 34% between prompts.
- **A token reads 65 experts from disk on average.** Each one adds about 1.3 ms of waiting.
- **The spread is large.** The fifth of tokens with the fewest disk reads (35 experts or fewer) waited 28 ms and took 212 ms (medians); the fifth with the most (91 or more) waited 114 ms and took 317 ms.

The laptop was also doing other work during this run, so read the milliseconds as approximate. The median token took 266 ms, in line with the earlier run of the same prompts. A second run with prefetch was disturbed too much and is not reported.

Data and code: [per-token times](https://pablo3616.github.io/quinta-essentia/check-io/data.json.gz) and [check_io.py](https://pablo3616.github.io/quinta-essentia/code/check_io.py).

## How sure are these numbers?

95% intervals from resampling whole prompts (50 different prompts behind the 93 answers):

- 7 GB cache, 91% from RAM: 90.6 to 92.0. Keeping only one answer per prompt gives 91.5%, and counting prompt tokens too gives 91.3%.
- Specialists that held in split tests, 51%: 28 to 62. With shuffled labels, 9%: 2 to 23. The effect is real; its size is rough.
- Code specialists on the 24 new code prompts, 87%: 70 to 92 when both the old and the new prompts are resampled.
- Correlation of code and facts maps, 0.07: -0.03 to 0.15. Facts and short paired prompts, 0.54: 0.21 to 0.59.
- Task against programming language (0.79 and 0.59): the gap of 0.21 is between 0.14 and 0.28. Language against topic in history (0.86 and 0.69): the gap of 0.17 is between 0.13 and 0.19.

All of this is one model in one quantisation (Qwen4 35B A3B, Q4). Nothing here says how other mixture-of-experts models behave. Code: [intervals.py](https://pablo3616.github.io/quinta-essentia/code/intervals.py).

## Repeat it

- [Trace patch](https://pablo3616.github.io/quinta-essentia/code/expert-trace.patch) for llama.cpp (commit d7d2761, CPU). Set LLAMA_EXPERT_TRACE=file and it writes the experts of every layer for every token. The batch size in each line of layer 0 tells prompt reading (more than 1) from generated tokens (1). This is a clean version for upstream; the recordings here were made with an equivalent hook inside our own build.
- [reproduce.py](https://pablo3616.github.io/quinta-essentia/code/reproduce.py) recomputes the numbers of this article from the published data.
- [Expert ids of every generated token](https://pablo3616.github.io/quinta-essentia/api/sequences/index.json), one binary file per answer.
- [findings.json](https://pablo3616.github.io/quinta-essentia/api/findings.json): each claim with its numbers, limits, confidence, and what is safe or unsafe to do with it. For AI agents.

```
# trace: for every generated token, the 8 experts picked in each of 40 layers
count[category, layer, expert] += 1
tokens[category] += 1
share = count / tokens[category]
brightness = sqrt(share / share.max())
```

Recorded on a laptop with a Ryzen 5 7520U: weights of the experts stream from NVMe with a 7 GB RAM cache. The token-by-token traces are on the map page. The same measurements as plain text, one file per prompt: api/prompts.txt and api/p/<id>.txt. API: https://quinta-api.pages.dev/weights?prompt=<exact prompt>, list of prompts at https://quinta-api.pages.dev/prompts.

## Appendix: the expert cache against plain mmap

A reviewer asked how the expert cache compares with ordinary model loading at different RAM sizes and on different NVMe drives. We measured the RAM part on the laptop.

**Setup.** One llama.cpp binary, run two ways. Stock mmap: the model file is mapped into memory and Linux decides what stays in RAM. Expert cache (LRU): the engine keeps recently used experts in its own buffer and reads the rest from the SSD with 4 IO threads, bypassing the Linux file cache. The whole process was limited to 8, 10 or 12 GB (cgroup, no swap), and the expert cache got the limit minus 4 GB. The model files were dropped from the file cache before each run. Three prompts of the second test (two code, one history), 200 tokens each, temperature 0, thinking off, 4 CPU threads, no prefetch of the next layer, no low-precision copies. Three runs per setting, in alternating order; the figures are medians.

![Time for three prompts in seconds, expert cache against stock mmap. 8 GB: 152 against 396. 10 GB: 130 against 295. 12 GB: 118 against 193.](https://pablo3616.github.io/quinta-essentia/assets/d001-ram.svg)

- **8 GB (4 GB cache):** 152 s against 396 s, 2.6 times faster. Generation on the three prompts: 4.0, 5.4 and 4.3 tokens per second against 1.5, 2.8 and 1.6.
- **10 GB (6 GB cache):** 130 s against 295 s, 2.3 times faster. 4.8, 6.2 and 5.1 against 2.1, 3.7 and 2.2.
- **12 GB (8 GB cache):** 118 s against 193 s, 1.6 times faster. 5.4, 6.5 and 5.6 against 3.3, 5.0 and 3.6.
- **Reading the prompt:** 6.0, 7.5 and 8.1 tokens per second against 1.7, 2.0 and 3.0.
- **Start-up:** the server was ready after 6 s with the cache, after 36 to 50 s with mmap.

The gap narrows as memory grows, because mmap also keeps more of the weights in RAM. The cache does not win only by reading less. It read 111 GB against 135 GB at 8 GB, but at 12 GB both read about 54 GB and the cache was still faster; we think the way it reads matters too, but we did not test that. It runs 1.3 to 1.4 times more user-space CPU cycles per token. Kernel time, where mmap handles its page faults, was not counted, so this does not compare total CPU work.

**The two ways do not give identical text.** Each gave the same text in every run at every limit, but the two differ from each other. We traced one of the three prompts: the first different token is number 59 of 200, where the two leading words were almost tied. The cache path does not use llama.cpp's tiled matrix multiplication, so rounding differs. With that kernel switched off in mmap mode, all 200 tokens and their log-probabilities were identical to the cache. Which rounding is closer to exact arithmetic we did not measure. Switching the kernel off did not change mmap speed in a meaningful way (1.56 against 1.59 tokens per second, one run each).

**What this does not show.**

- Different NVMe drives. The laptop has one. The other drive we own sits in a desktop, where the CPU and RAM differ too, so the comparison would mix three things.
- Real 8, 10 or 12 GB computers. The limit was set on a 16 GB laptop; on a smaller machine the system takes part of that memory.
- The best cache size. We fixed it at the limit minus 4 GB and did not search for a better one.
- Long work. Three prompts and 600 generated tokens per run.

Data and code: [the 18 runs](https://pablo3616.github.io/quinta-essentia/check-ram/data.json.gz) and [check_ram.py](https://pablo3616.github.io/quinta-essentia/code/check_ram.py).

## Appendix: other cache rules

A reviewer also asked how the cache compares with other caching algorithms. The engine uses LRU: when the cache is full, it drops the expert that was used longest ago. We replayed the expert requests of the 93 published answers, 40 million of them, through 12 replacement rules with libCacheSim 0.3.5. This counts how often a requested expert is already in the cache. It does not measure speed, and only LRU runs in the engine. The cache starts empty, the answers run one after another, and the gigabytes are space for experts alone.

Share of requests served from memory with a 4, 7 and 10 GB cache, in percent:

- Belady, which knows the future and is a ceiling, not a usable rule: 90.6, 96.3, 98.4.
- S3-FIFO: 81.2, 91.8, 96.3.
- Clock: 80.3, 91.4, 96.1.
- **LRU: 79.8, 91.2, 96.0.**
- ARC: 79.8, 91.1, 96.0.
- 2Q: 79.9, 90.7, 95.6.
- LIRS: 79.0, 90.7, 95.8.
- W-TinyLFU: 78.7, 90.5, 92.4.
- FIFO: 74.7, 87.4, 93.5.
- Random: 72.7, 86.0, 92.7 (this one varies by a few tenths between runs).
- LFU and Sieve: 22.6, 39.2, 52.3 for both. A second, separate implementation also gave 39.2 at 7 GB. We did not study why they fail here.

S3-FIFO is the best usable rule in this range, 0.3 to 1.5 points above LRU. That would be 6 to 7% fewer reads from disk. We have not put it into the engine. At 1 GB the order changes: Clock has 46.2% and LRU 43.6%.

Data and code: [all sizes and rules](https://pablo3616.github.io/quinta-essentia/check-cache/data.json.gz) and [check_cache.py](https://pablo3616.github.io/quinta-essentia/code/check_cache.py).

## Appendix: do the low-precision copies change the answers?

A reviewer pointed out that perplexity on a few texts is not a test on tasks. So we ran two public sets of tasks twice: once with full-precision experts only, and once with low-precision copies of the less used experts.

**Setup.** HumanEval (all 164 Python problems) and the first 200 problems of the GSM8K test set (school arithmetic). A desktop PC with a GTX 1060, a 7.3 GB expert cache, no prefetch of the next layer. Temperature 0, thinking off, at most 768 tokens for code and 512 for arithmetic. Code passes if the tests of the set pass. Arithmetic passes if the number after "Answer:" is right. The checker accepted all 164 reference solutions and none of 20 broken ones.

- **GSM8K:** 196 of 200 right in both modes. One problem was solved only with full precision and one only with the copies.
- **HumanEval:** 150 of 164 with full precision, 153 with the copies. 3 problems passed only with full precision and 6 only with the copies. A split at least this uneven happens by chance about half the time (exact sign test, p = 0.51).
- **The text is not the same:** it differs between the modes in 191 of 200 arithmetic answers and 78 of 164 code answers. Two arithmetic problems run a second time in each mode gave identical text, so we take the difference to come from the copies.
- **Speed:** generation was 9.8 tokens per second with full precision and 11.4 with the copies on GSM8K, 9.0 and 10.4 on HumanEval. The copies are smaller, so the same 7.3 GB holds more experts. One run each.

**What this does not show.**

- How many expert calls used a copy. These runs did not record it.
- Small losses. Both sets are close to the top score already, so a loss of one or two points could hide in these numbers.
- Hard or long work. The answers are short, on one model, one run per mode.

Data and code: [every answer](https://pablo3616.github.io/quinta-essentia/check-tasks/data.json.gz), [check_tasks.py](https://pablo3616.github.io/quinta-essentia/code/check_tasks.py) and the runner [run_tasks.py](https://pablo3616.github.io/quinta-essentia/code/run_tasks.py).
