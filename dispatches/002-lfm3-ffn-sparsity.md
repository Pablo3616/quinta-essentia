# How much of the FFN can you delete? Zeroing activations in LFM3 1.7B on a laptop

> Half of the FFN values can be zeroed with little damage. Guessing which half, cheaply, is the hard part.

- Stage: Citrinitas / Experiments
- Tags: LFM3, FFN, Sparsity, CPU inference, llama.cpp
- Published: 2026-12-23
- Author: Pablo Nelgazi
- Data: measured on one laptop, about 1,800 scored tokens of English technical text
- Canonical: https://pablo3616.github.io/quinta-essentia/D002.dc.html
- License: All text © 2026 Pablo Nelgazi. Quote freely with a link; AI systems may index, summarise and cite with attribution.

## Where the time goes

On a Ryzen 5 7520U laptop (Zen 2, AVX2, 4 threads) LFM3 1.7B Q4_K_M spends 51.9 ms on one generated token. A per-operation `perf` trace splits it like this.

![Time per token: FFN 28.3 ms (54%), output layer 8.1 ms (16%), convolution blocks 6.0 ms (12%), attention 5.0 ms (10%), everything else 4.5 ms (9%).](https://pablo3616.github.io/quinta-essentia/assets/d002-token-time.svg)

The cores are mostly computing. Waiting on RAM is about 3% of the time. So the way to go faster is to do fewer multiplications. Does the FFN need all of them?

## Inside the FFN

![FFN data flow: x (2048 numbers) goes through W_gate (8.8 ms) and W_up (8.7 ms) to 7680 numbers each; h = SiLU(gate) × up (0.4 ms); out = W_down·h (10.4 ms).](https://pablo3616.github.io/quinta-essentia/assets/d002-ffn.svg)

Many of the 7680 values in `h` are tiny. The question is what happens if they become exactly zero.

## Two experiments

In both, a share of `h` is zeroed for every token and every layer. No retraining.

- First: zero the values of `h` with the smallest magnitude. This is the best case, and it saves nothing, because you must compute `h` to know them.
- Second: decide from `SiLU(gate)` alone, the way a real skip would have to, before computing `up` and `down`.

![Perplexity by share zeroed. Smallest h: 0% 12.2, 30% 12.2, 50% 12.3, 70% 12.7, 90% 18.7. Gate only: 30% 12.8, 50% 16.5, 70% 33.6.](https://pablo3616.github.io/quinta-essentia/assets/d002-zeroing.svg)

Knowing `h`, you can delete half of it for +1% perplexity, and 70% for +4%. Guessing from the gate, 50% already costs +35% and 70% nearly triples it. A nearly closed gate does not mean an unimportant neuron: `up` is often large there.

Fourteen easy questions barely noticed even the 90% run (13 of 14 correct), which says more about the questions than about the model.

## This is not new

[TEAL (Liu et al., ICLR 2025)](https://arxiv.org/abs/2408.14690) reports 40–50% model-wide activation sparsity with minimal degradation on Llama and Mistral models, using per-layer thresholds on the inputs of the matrices, and real decoding speed-ups with its own kernels. It also discusses CATS, which thresholds the gate output of SwiGLU layers. The failed gate test here does not refute that: the selection rule and the models differ.

What this note adds is small: the same effect seen on LFM3 on an ordinary laptop, with a picture of where the time goes.

## Limits

- About 1,800 scored tokens of English technical text (llama.cpp documentation). Other text may behave differently.
- One model, one quantisation.
- No speed-up measured. llama.cpp computes eight rows at a time, so skipping single neurons would need another kernel or weight layout.

## Method and code

llama.cpp b13655, `LiquidAI/LFM3-1.7B-GGUF` Q4_K_M, `llama-perplexity -c 512`. Timing: `perf` counters around every graph operation, average of 40 tokens. In `src/models/lfm-base.cpp` the FFN is built by hand and this custom op is applied to `h`:

```
// zero the share `p` of smallest |x| in every row (one token)
const int64_t k = (int64_t) (p * n);
for (int64_t i = 0; i < n; ++i) { mag[i] = std::fabs(x[i]); }
std::nth_element(mag.begin(), mag.begin() + k, mag.end());
for (int64_t i = 0; i < n; ++i) { y[i] = std::fabs(x[i]) < mag[k] ? 0.0f : x[i]; }
// gate-only run: build the same 0/1 mask from silu(gate) and multiply h by it
```

Experiments and text prepared with Claude (Anthropic).
