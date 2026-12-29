# Architecture

**roofline.c** is a transformer inference engine in C. It is a research project
first: the goal is correct, measurable inference, and speed only after
correctness is provable. Nothing here concerns product tiers or deployment
targets — the engine is capacity-agnostic and the same core serves a 100 MB
encoder and an 8 B language model.

---

## 1. Principles

These are not aspirations; each one already shows up in the code.

**Correctness before speed, and correctness is a number.** Every stage ends with
a numeric gate against a reference implementation, not a demo. A kernel that is
fast and subtly wrong is worse than no kernel, because it poisons everything
measured after it.

**Fail loudly on the unknown.** The GGUF reader reports `UNSUPPORTED` with
`nbytes == 0` for tensor types it cannot size, rather than guessing a block
size. A guess turns an unreadable file into silently wrong tensor offsets — the
worst failure mode a loader has.

**Zero-copy where the data is large.** Weights are `mmap`'d once and never
copied. A 4.58 GiB model loads in under 10 ms because nothing is read until it
is touched.

**All allocation flows through arenas.** There is no `free()` in the forward
pass. A forward pass allocates the same shapes in the same order every call, so
a bump pointer makes that free and removes fragmentation and leaks from the hot
loop entirely.

**Deterministic reduction order.** Floating-point addition is not associative,
so a reduction that splits differently across 4 and 8 threads produces different
bits. Every reduction here uses a fixed, thread-count-independent order. This
costs a little performance and buys the ability to regression-test accuracy at
all — without it, "did this kernel change the output?" is unanswerable. Since
2026-11-06 the threads exist (`src/pool.c`) and the rule is gated rather than
promised: `test_gemm`, `test_mha` and `test_vit` run on pools of several sizes
and `memcmp` the result against one thread.

**Measure, do not claim.** Every performance number in this repository is
reproducible from a command in it, or it is labelled a target.

## 2. Layers

Each layer depends only on those below it.

```
  models/     llama (causal LM)          vit (image encoder)
  ─────────────────────────────────────────────────────────
  graph/      op sequencing · KV cache (LM) · batching (ViT)
  ─────────────────────────────────────────────────────────
  ops/        matmul softmax attention layernorm rmsnorm
              rope gelu swiglu
  ─────────────────────────────────────────────────────────
  backend/    cpu-scalar │ cpu-simd (NEON, AVX2/VNNI) │ metal
  ─────────────────────────────────────────────────────────
  quant/      block formats · quantize · imatrix calibration
  ─────────────────────────────────────────────────────────
  io/         gguf loader · tokenizer (LM) · image preprocess (ViT)
  ─────────────────────────────────────────────────────────
  core/       arena · tensor descriptor · errors · threading
```

`backend/` is a vtable, not a compile-time switch. The same graph runs on any
backend and the outputs are compared against each other — a Metal kernel that
disagrees with the scalar CPU kernel is a bug with a known location.

## 3. Two model families, one substrate

The engine runs both a causal language model and a ViT image encoder. That is
not scope creep: it is the argument that the backend abstraction is real rather
than asserted, and the two exercise opposite halves of the performance problem.

| | Causal LM (Llama family) | Image encoder (CLIP / BioCLIP family) |
|---|---|---|
| Input | token ids | one image, or a batch |
| Normalization | RMSNorm | LayerNorm |
| Position | RoPE | learned embeddings |
| FFN | SwiGLU | GELU |
| Attention | causal mask, GQA | bidirectional, no mask |
| Entry | embedding lookup | patch-embed convolution |
| Exit | logits, sampling | CLS pooling, projection |
| State | KV cache across tokens | none |
| Bottleneck | **memory-bound GEMV** | **compute-bound GEMM** |

**Shared:** `core/`, `io/gguf`, `quant/`, `backend/`, and the matmul, softmax
and attention ops.

The last row is why both are worth having. Autoregressive decode reads every
weight once per token, so it is bandwidth-bound and the ceiling is arithmetic —
that is what the project is named for. Encoding images is compute-bound at high
arithmetic intensity. One engine, two rooflines, and a kernel tuned for one is
measurably wrong for the other.

## 4. Numerics

**Accumulate in fp32, always** — including for quantized inputs, where the
products are integer but the block scales are not. fp16 accumulation is a
frequent source of quiet drift in attention.

**Dequantize inside the inner loop.** Never materialize dequantized weights to
memory. On a bandwidth-bound decode the compression ratio *is* the speedup;
writing fp16 weights out to compare against destroys the entire benefit.

**One reference per op.** Every op has a scalar fp32 implementation that is
never optimized. It is the definition of the op. Optimized kernels are checked
against it, not against each other.

## 5. How accuracy is proven

The part that makes this a research project rather than a demo.

**Three levels of gate:**

1. **Per-op, against golden vectors.** Inputs and outputs captured from PyTorch,
   committed as fixtures. Tolerance is stated per op, not global.
2. **End-to-end, against the reference model.** For the LM, logit parity: max
   |Δ| < 1e-4 in fp32. For the encoder, embedding cosine similarity ≥ 0.9999
   against the PyTorch forward on the same image.
3. **Task metric, after quantization.** Numerical closeness is not the goal —
   task accuracy is. For an LM that is perplexity on held-out text. For a
   classifier it is top-1 and top-3 over the real label space.

**And one place where a tolerance would be the wrong instrument.** Preprocessing
is gated at *equality*, byte for byte, against PIL. A tolerance there is not
merely loose, it is self-defeating: PIL resamples in fixed point and clips to a
byte between passes, so the smallest "reasonable" disagreement — 1/255 of a
channel — is ~1.4e-2 once divided by a CLIP std, roughly 500x the 2.5e-5 that
f16 weights cost on the embedding. Any tolerance wide enough to admit a
close-but-different resampler is wide enough to swallow the measurement this
engine exists to make. The input to a measurement has to be exact, or the
measurement is of something else.

**The regression harness is the deliverable, not a side effect.** Every kernel
change reruns levels 1 and 2, and any change beyond tolerance fails. Most
from-scratch engines optimize and hope; the interesting research question here
is not "can this be made fast" — it can — but **what accuracy each optimization
actually costs**, measured rather than assumed.

That question is what the quantization work in stage 02 exists to answer, and it
is only answerable because of the deterministic reduction order in §1.

## 6. Memory model

| Region | Lifetime | Backing |
|---|---|---|
| Weights | process | `mmap`, `PROT_READ`, never copied |
| Activations | one forward pass | arena, reset per call |
| Scratch | one op | arena `mark`/`release` |
| KV cache (LM) | one sequence | its own arena, persistent; fp32, 2 × layers × KV heads × head width × 4 bytes a token |
| Metadata | process | arena, allocated once at load |

The reservation is deliberately far larger than the resident set. Pages cost
nothing until written, so arenas are sized for the worst case and the high-water
mark is reported rather than guessed.

## 7. Status

| Component | State |
|---|---|
| `core/arena` | **built**, 54 checks, clean under ASAN+UBSan |
| `io/gguf` | **built**, 74 checks, verified against a 4.58 GiB model; a block type's *rows* must be whole blocks (2026-12-12; it checked only the total) |
| `ops/` reference kernels | **built**, 79 checks: PyTorch golden vectors with a tolerance per op, and every negative dimension refused with nothing read or written |
| `core/pool` threading | **built**, 135 checks and clean under TSAN; chunks claimed from an atomic counter (4 P + 4 E cores), 1 µs per dispatch MEASURED (quiet, 2026-12-12; 2 µs loaded); NULL means "run inline" |
| `gemm` stage-02 kernel | **built**, 226 checks (2026-12-25) against the reference and bit-identical across pool sizes; NEON 4x4 tile, 82.0–83.7 GFLOP/s one thread = 80–84% of the same-run peak, 34x the reference; 374.5 GFLOP/s on 8 threads = 76.8% of the same-run 8-thread peak (median of three quiet `make flops`, 2026-12-12; 85.6% on 11-06 was against a load-depressed peak); the ViT forward's matmuls run through it |
| `quant/` dequant | **built** for F32 (zero-copy), F16, Q8_0, Q4_K and Q6_K — for a block type it is a gate's other half, not the forward's path |
| `quant/` reference | **built**: `tc_ref_linear_q` (`src/quant.c`), the definition of a Q8_0, Q4_K or Q6_K weight times fp32 activations, read from the blocks in place; gated against dequantize + `tc_ref_linear` at 8e-7 of sum\|x·w\| against a measured 8.2e-8 (Q8_0), 7.7e-8 (Q4_K) and 6.1e-8 (Q6_K); the Q4_K scale packing checked against a separate encoder on all 64 codes × 8 slots; on real blocks (opt-in, `TC_REAL_GGUF`) every one of 24,576 Llama-3.1-8B Q4_K superblocks carries ggml's quantizer fingerprint (top 6-bit code 63), and so does every Q6_K superblock read (a scale code of −128, extreme q at the negative end); all 33 Q6_K tensors span 210 bytes a superblock |
| `gemm` quantized kernel | **built** for Q8_0, Q4_K and Q6_K: `tc_linear_q`, blocks decoded in registers (GEMV) or into a 4-row L1 panel swept by the fp32 tile (M ≥ 4); gated against `tc_ref_linear_q` at 6e-6 of sum\|x·w\| against a measured 4.8e-7 / 4.6e-7 / 4.4e-7, bit-identical to `tc_linear` on the dequantized matrix and across pools of 1–8; GEMM 0.98–1.00x the fp32 kernel for Q8_0 and Q4_K; GEMV on 8 threads 52.1 GB/s of weights (Q8_0, 84% of the measured 62) and 23.2 GB/s (Q4_K, 37%: decode-bound) — median of three quiet `make flops`, 2026-12-12; Q6_K's throughput not yet measured on a quiet machine |
| x86 build | `make X86=1` (scalar fallbacks) and `make X86=avx2` (AVX2 + FMA kernels, `src/*_avx2.h`) pass every test under Rosetta 2 on the M1, 2026-12-25; never built on Linux, never timed; no VNNI kernel (`docs/X86_PORT.md`) |
| `mha` stage-02 kernel | **built**, 4643 checks against the reference and bit-identical across pool sizes; 4-row strip, 43.1–47.6 GFLOP/s one thread over runs = 42–47% of the same-run peak, 5.5x the reference; 186.7 GFLOP/s on 8 threads = 38.3% of the same-run 8-thread peak (quiet, 2026-12-12); the ViT forward's attention runs through it |
| `models/vit` | **built**, 42 checks; fp32 embedding cosine 0.999999919 vs PyTorch; five taps and the embedding bit-identical between one thread and a pool of every CPU |
| `tc-inspect` | **built** |
| `tc-bandwidth` | **built**; M1 read bandwidth 62 GB/s, measured (spec 68.26) |
| `tc-flops` | **built**; fp32 peak 101.8–102.1 GFLOP/s /thread, 473.7–496.9 /chip (median 487.4) over three quiet runs on 2026-12-12; ridge 7.6–8.0 flops/byte; loaded runs read 433.9–456.8 |
| `io/` tokenizer | **built** for the Llama-3 family (`llama-bpe`), 17,438 checks; splits and ids at equality on 1549 texts against the `regex` package reading the text as Unicode 15.0.0 and open_clip's merge loop, and on 347 texts with the real 128,256-token vocabulary (opt-in, `TC_REAL_GGUF`); special tokens by llama.cpp's published rule (control tokens on request, user-defined ones always, the longest spelling first), 614 texts both ways and 141 on the real vocabulary; the set of tokens that end generation (three keys, three names), held on the real vocabulary to the ids another engine lists; the tokenizer of the model's own library was read, not run: its Unicode version is DERIVED |
| `ops/` LM reference kernels | **built** (`src/lm_ops.c`): rmsnorm, swiglu, rope (adjacent pairs, angles in double), causal grouped-query attention; each gated against float64 torch |
| `models/lm` | **built** in fp32 for the Llama family, 277 checks; max \|Δlogit\| 1.7e-5 against float64 torch on two tiny random-weight models (bound 1e-4), the same bits on any pool; Q8_0 / Q4_K weights read in place; compared once by hand with a llama.cpp server build on the tiny fixture (log-probabilities within 3.8e-5 on its fp32 path; the harness is not in this repository, so that is a measurement and not a gate); not yet run on a real model |
| KV cache | **built**: static, fp32, one sequence, rewindable; any cut of a sequence into calls gives the whole run's bits on the reference kernels, and max \|Δlogit\| 1.5e-5 on the stage-02 ones |
| sampler | **built**, 8,059 checks; greedy, or temperature then top-p on a seeded splitmix64 stream; the same token as a full sort on 4000 random cases |
| JSON mask | **built**, 8,656 checks; a byte-level RFC 8259 acceptor (Python's `json` agrees on 4030 strings) masks the vocabulary, and a token budget guarantees a complete object |
| `tc-generate` | **built**, 105 checks on the tool as a program (`test_generate`); prompt → text, stops at every end-of-generation token and prints the set first, control tokens kept off stdout; prefill and decode timed apart, cache size and peak RSS reported |
| Unicode tables | Unicode 15.0.0, by definition: the version the family's reference tokenizer classed by while the models were trained (MEASURED on tiktoken 0.4.0, the release the reference code of Llama 3 pins: its classes equal this table on all 1,112,064 scalar values, `tools/measure_tiktoken_classes.py`, not part of `make`; DERIVED from sources and release dates for its other releases); made from the `regex` package (2026.9.3, Unicode 17.0.0) less the code points assigned later, equal to the 15.0.0 data files on every code point; `test_tokenizer` holds every code point to them, against a fixture that learns what 15.0.0 had assigned from another source |
| `io/` image preprocess | **built**, 70 checks; byte-exact vs PIL on 6 cases, clean under ASAN+UBSan |
| `io/` ppm decoder | **built**, 93 checks; P6/P5 only, strict header, gated against the preprocessing fixture |
| `tc-encode` | **built**; file → embedding, and `--compare` measures what a precision costs |
| Tensor descriptor | deferred by design until a graph needs it (`src/ops.h`) |
| Everything else | planned — see `README.md` |

Every check count above is what `make` printed on 2026-11-06, except `io/gguf`
and `quant/`, which are 2026-12-12 (`test_quant`: 1955 checks; `make`: 6262), and `ops/`,
`mha`, Q6_K and the LM half, which are 2026-12-25 (`make`: 42,772 checks in 15 test programs; 43,844 with a real Llama-3.1-8B Q4_K_M file given
through `TC_REAL_GGUF`, of them 2905 in `test_quant`, 18,082 in `test_tokenizer`, 8,059 in
`test_sampler` and 8,994 in `test_json_mask`). The scalar ViT
forward cost **67.5 s of CPU per image**, single-threaded — the user time of
`/usr/bin/time -p ./build/test_vit`, three runs, 67.4–67.7 s on 2026-09-12 —
which against the ≈162 GFLOP of matmuls a ViT-L/14 image needs (derived from
the shapes) is ≈2.4 GFLOP/s, far below any roof. That was the reference
kernels doing their job — being obviously correct — and it is the measurement
that said kernel work pays for the encoder. With the stage-02 GEMM carrying
the matmuls the same three-run measurement was **2.81–2.89 s**, a 23x; with
`tc_mha` carrying attention as well it is **2.19–2.21 s**, a 31x, and the
embedding cosine against PyTorch is still 0.999999919.

What is left is no longer guesswork. A 1 ms `sample` profile over a forward
re-run in one process — so the 1.2 GiB mapping is resident and the samples are
compute rather than page-fault stalls — split the one-thread forward as:
matmuls 1.89 s (67%), attention 0.14 s, GELU's `erff` 0.07 s, layernorm and the
residual adds 0.04 s. The one thread was the big remaining multiple (the chip
peak is a measured 4.3–4.5x one core), and on 2026-11-06 it was spent:
`src/pool.c` runs both kernels on all eight cores and the forward is
**0.52 s** (best of 40 resident forwards, 0.521–0.528 across them,
`tc-encode --threads=8 --repeat=41`, quiet machine, 2026-12-12, built at
`d0f5214`), a 4.3x against 2.24 s on one thread, with the bits unchanged. The same profile on the eight-thread forward
then showed the reference norms, GELU and adds at 16–18% of its *wall* time —
seven workers asleep while one thread ran them — so they now run on the pool
too, as the reference kernels called on row ranges; that took the forward from
0.65 to 0.55 s. On 2026-12-12 the quantized kernels followed (`tc_linear_q`,
see README); since 2026-12-25 the LM forward reads its quantized weights through them
(`src/lm.c`), on fixture models only; the ViT forward does not use them. Use user time, not wall
time, for single-thread work: wall time also counts any time the machine spends
asleep, and on 8 GiB it counts re-faulting a mapping that did not stay
resident — both were visible in these measurements. For the pool, wall time is
the metric and CPU time beside it says what the parallelism actually was
(7.9x of CPU for a 4.3x wall speedup on a quiet machine: the efficiency cores
and the spin). The forward's ~0.075 s over the kernel sum (0.449 s, DERIVED from
the one shape `tc-flops` times) was attributed on 2026-12-12 by timing each op
inside the forward (a scratch copy of `tc_vit_encode`, memcmp-identical to it;
the numbers are in the commit that changed this paragraph): +0.038 s the
matmuls, which run below that one shape's best-of-5 figure; +0.034 s the
row-wise reference ops (GELU 0.022 of it); +0.003 s attention; +0.002 s patch
embedding and projection. Pool wake-ups and page faults are each under 0.002 s.

The GGUF reader's correctness argument is worth recording: across 292 tensors of
a real Llama-3.1-8B Q4_K_M file, tensor payloads tile the data section exactly —
4,912,898,304 bytes of 4,912,898,304, none unaccounted. A single wrong block
size in the type table would leave a gap or an overlap. That is evidence, not a
claim.
