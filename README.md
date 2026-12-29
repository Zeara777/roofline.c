# roofline.c

A transformer inference engine written from scratch in C.

Named for the constraint the whole project turns on: autoregressive decode reads
every weight once per token, so it is bandwidth-bound. That gives a hard ceiling
before a single kernel is written — on this M1, 62 GB/s divided by the model's
size in bytes. It is both the optimization target and the signal to stop. The
62 is measured, by `make bandwidth`; Apple's spec sheet says 68.26, and every
ceiling here used that unmeasured figure until 2026-09-11.

Building a transformer inference engine from scratch in C, one layer at a time.
Design and the accuracy discipline: [`ARCHITECTURE.md`](ARCHITECTURE.md).
Research findings for the image-encoder path: [`docs/VIT_RESEARCH.md`](docs/VIT_RESEARCH.md).
The staged build plan: [`docs/bare-metal-transformers.html`](docs/bare-metal-transformers.html).
Commit-time and cadence security guards: [`docs/SECURITY_GUARDS.md`](docs/SECURITY_GUARDS.md).

```
01  fp32 forward pass — GGUF loader, ViT encoder    ← encoder done; the LM half
    (BPE tokenizer, RMSNorm/RoPE/GQA/SwiGLU, KV cache, sampler) runs on test
    models and has not run a real one
02  quantization + hand-written SIMD (NEON on M1, AVX2/VNNI on x86)
                                                    ← opened: NEON GEMM and
    attention at 80% / 45% of the one-thread roof, now on all eight cores with
    the bits unchanged (encode 2.24 s → 0.52 s); Q8_0 / Q4_K / Q6_K kernels that
    read the blocks in place, gated against their own reference
03  Metal backend
04  serving layer — paged KV cache, continuous batching, streaming HTTP
05  training in C — every backward pass derived by hand   (companion binary)
```

## Build

```sh
make            # build tools and run tests (disk-checked first)
make tools      # just the binaries
make test       # just the tests
make STRICT=1   # add -Wconversion -Wsign-conversion -Wdouble-promotion
make ASAN=1     # address + UB sanitizers (use for tests, never benchmarks)
make TSAN=1 test # ThreadSanitizer: the gate for the pool and the kernels on it
make X86=1      # baseline x86-64: the scalar fallbacks (Rosetta 2 on an M1)
make X86=avx2   # x86-64 with the AVX2 + FMA kernels; correctness only there
make bandwidth  # measure memory bandwidth, the roofline's denominator
make disk       # just the disk guard
```

### Session summaries

Every session writes a summary to `~/.claude/session-summaries/CPT/YYYY-MM-DD-<slug>.md`
— deliberately outside the repo, so one can never end up in a commit or a PR. A `Stop`
hook checks the rule and reminds when a summary is owed; it stays quiet when today's file
already exists, and quiet when the session produced no commits and no working-tree
changes, since a read-only session has nothing to summarize.

```sh
make summary SLUG=vit-forward     # scaffold today's file
scripts/session-summary.sh list   # what exists
scripts/session-summary.sh path   # where they go
```

### Disk

This project pulls model checkpoints measured in gigabytes and writes GGUF
exports beside them. Running out of disk mid-export leaves a truncated file that
still parses far enough to look plausible, so `scripts/check-disk.sh` runs
before every `make test` and, via a `SessionStart` hook in
`.claude/settings.json`, at the start of every session. Thresholds are
`ROOFLINE_DISK_FAIL_GIB` (default 5) and `ROOFLINE_DISK_WARN_GIB` (default 15).

C11, no dependencies beyond libc (pthreads live there on both targets). Clean
under `-Wall -Wextra -Wpedantic`, under `STRICT=1`, under ASAN+UBSan, and under
TSAN.

Binaries are prefixed `tc-` — transformer-in-C — (`tc-inspect`,
`tc-bandwidth`, later `tc-quant`, `tc-serve`). Deliberately never a bare `tc`: that is iproute2's
traffic-control binary on Linux, and stage 02 targets an x86 Linux box.

## What works now

**`arena.c`** — bump allocator over a lazily-committed `mmap` reservation.
Every allocation in the engine goes through it. No `free()`: memory returns via
`arena_reset()` or scoped `arena_mark()`/`arena_release()`. A forward pass
allocates the same shapes in the same order every token, so a bump pointer makes
that free and removes any chance of a fragmentation or leak bug in the hot loop.

**`gguf.c`** — zero-copy GGUF v2/v3 reader. The file is mapped once, `PROT_READ`;
metadata is parsed into arena-allocated descriptors whose strings and tensor
payloads are pointers *into* the mapping. Nothing is copied. Every read is bounds
checked against the mapping, so a truncated or corrupt file produces a message
rather than a segfault.

**`tc-flops`** — the other roof. `tc-bandwidth` measured the memory ceiling;
this measures the compute one, and then measures the engine's own kernel against
it, which is the number that decides whether optimizing is worth anything.

```
$ ./build/tc-flops
  fp32 FMA, 16 independent chains, NEON 4-wide
    1 thread               101.8 GFLOP/s      <- 99.4% of the 102.4 spec product
    8 threads              487.4 GFLOP/s
  the ridge point
    487.4 GFLOP/s / 62.0 GB/s = 7.9 flops per byte
  tc_ref_gemm — the reference, the definition of the op
    [257,1024] x [4096,1024]^T      2.36 GFLOP/s   0.48% of peak
    arithmetic intensity 128.5 flops/byte
  tc_gemm — stage 02, NEON 4x4 tile, one thread
    [257,1024] x [4096,1024]^T     83.48 GFLOP/s   82.0% of 1-thread peak, 35.4x the reference
  tc_pool — 8 threads, one job of 8 empty chunks
    0.99 us per dispatch   (a ViT-L forward dispatches ~170 of them)
  tc_gemm — the same kernel, 8 threads
    [257,1024] x [4096,1024]^T    374.48 GFLOP/s   76.8% of 8-thread peak, 4.48x one thread
  tc_ref_mha — the reference, the definition of the op
    T=257, 16 heads of 64            8.25 GFLOP/s   8.11% of 1-thread peak
    0.787 s for 24 layers — the forward's second line, after the matmuls
  tc_mha — stage 02, 4-row strip, one thread
    T=257, 16 heads of 64           44.71 GFLOP/s   43.9% of 1-thread peak, 5.5x the reference
    0.145 s for 24 layers, of which 0.067 s is expf that neither kernel approximates
  tc_mha — the same kernel, 8 threads
    T=257, 16 heads of 64          186.71 GFLOP/s   38.3% of 8-thread peak, 4.14x one thread
    0.035 s for 24 layers
```

(Each line is the median of three `make flops` runs on a quiet machine,
2026-12-12, binaries built at `d0f5214`: 1-minute load 1.3–1.4 when they
started, no other process above 6% CPU. The 8-thread peak spread 473.7–496.9;
every other line moved less than 2%. The loaded 2026-11-06 runs had put the
8-thread peak at 438.4 — the load depressed the *peak*, not the kernel:
`tc_gemm` read 375.3 then and 374.5 now, so its share of the peak fell from
85.6% to 76.8% only because the denominator was measured honestly. Every
figure is one `make flops` away.)

Two things settle there. The spec product for one P core — 4 FMA pipes ×
3.2 GHz × 4 lanes × 2 — turns out to be within 0.6% of what the machine does,
which is unusually honest for a spec. And the encoder's matmul carries 128.5
flops per byte against a ridge of ~7.5, so it sits ~17x to the *right* of the
knee: **compute-bound at batch 1, measured on both axes rather than argued**.
The scalar reference is 0.52% of peak — that gap is stage 02's budget, and two
withdrawals are made. `tc_gemm` runs the matmul shape at 80–84% of the
single-thread peak (82.0–83.9 GFLOP/s across runs), 34x the reference it is
gated against. That left attention as the forward's second line, which a
profile then MEASURED rather than inferred — `sample` at 1 ms over a process
that re-runs the forward, so the 1.2 GiB mapping is resident and the samples are
compute and not page-fault stalls:

| line | per forward | share | % of 1-thread peak |
|---|---|---|---|
| `tc_gemm` matmuls | 155.2 GFLOP @ 82 GFLOP/s = 1.89 s | 67% | 80–84% |
| `tc_ref_mha` | 6.49 GFLOP @ 8.6 GFLOP/s = 0.76 s | 27% | 8.5% |
| GELU (`erff`) | 0.07 s | 2.6% | — |
| layernorm + adds | 0.04 s | 1.4% | — |

So `tc_mha` is the second withdrawal: 46–47% of the one-thread peak, 5.5x the
reference, and attention drops from 0.76 s to 0.14 s per forward — of which
0.067 s is `expf`, now half the kernel and the floor under it.

The third withdrawal is the other seven cores. `src/pool.c` runs both kernels
on a pool of threads that *claim* chunks rather than being assigned them — this
chip has four fast cores and four slow ones, and a fast core should simply take
more — and the chunks partition output elements, never a reduction, so the bits
are the same on one thread and on eight. `tc_gemm` reaches 76.8% of the
8-thread peak (4.48x one thread), `tc_mha` 38.3% (4.14x), and the forward goes
**2.24 s → 0.52 s** on this M1 with every tap and the embedding memcmp-identical
to the single-thread run (`test_vit` gates that). The norms, GELU and residual
adds are still the reference kernels, called unchanged on row ranges across the
same pool: a profile of the eight-thread forward put them at 16–18% of its wall
time, with seven workers asleep while the caller ran them, and that measurement
is why ops worth 4% of a one-thread forward were worth touching. The quantized
kernels — the stage's actual point — are below, under `tc_linear_q`.

**`tc-inspect`** — dumps a model's structure. Stage 01's first checkpoint.

```sh
./build/tc-inspect model.gguf              # header + metadata + type summary
./build/tc-inspect model.gguf --tensors    # also list every tensor
```

Against Llama-3.1-8B-Instruct Q4_K_M (4.58 GiB):

```
  gguf v3   alignment 32   file 4.58 GiB   tensor data 4.58 GiB
  architecture llama   layers 32   d_model 4096   heads 32   kv-heads 8   ctx 131072

  type      tensors       parameters          bytes    bits/wt
  F32            66           266304       1.02 MiB      32.00
  Q4_K          193       6498025472       3.40 GiB       4.50
  Q6_K           33       1531969536       1.17 GiB       6.56
  total         292       8030261312       4.58 GiB       4.89

  tensor data: 4912898304 bytes used of 4912898304 in the section  (exact tiling)

  roofline at 62.0 GB/s (M1 read, measured by tc-bandwidth): 12.6 tok/s decode
  (weights only — KV cache traffic makes the real ceiling lower)
```

Two things worth noting there. **Exact tiling** — 292 tensors' payloads cover the
data section with zero bytes unaccounted — is strong evidence every block size in
the type table is correct; a single wrong size would leave a gap or an overlap.
And the whole 4.58 GiB file loads and parses in under 10 ms, because nothing is
read until it is touched.

**`ops.c`** — the scalar fp32 reference kernels: GEMM, linear, LayerNorm, exact
and quick GELU, softmax, multi-head attention. They are the *definition* of each
op — never optimized, never vectorized, never threaded — and every later kernel
is checked against them. Gated against PyTorch golden vectors in
`tests/fixtures/ops.gguf`, with a tolerance per op. A negative dimension is
refused before it is cast to an index: the call reads and writes nothing.

**`gemm.c`** — stage 02 opens: the fp32 GEMM, NEON 4x4 register tile, sixteen
independent accumulators so the FMA pipes run at throughput rather than
latency, and a B-panel-outer loop order that streams the 16 MiB weight matrix
from memory once instead of 65 times. Gated against `tc_ref_gemm` in
`test_gemm` (226 checks: every refused negative dimension, every tile/tail path, golden vectors, bit-stable
reruns, and the same bits on pools of 2, 3 and 8 threads), tolerances ~10x the
measured reassociation error. The reduction order of each output element is a
fixed function of (M, N, K), so threading partitions 4-column panels of C,
never K, and the bits cannot depend on thread count — `memcmp` is the gate,
not a tolerance. On x86 with AVX2 + FMA the tile is 3x4 (`gemm_avx2.h`), as
`tc_mha`'s and `tc_linear_q`'s kernels have AVX2 forms, all under the same gates —
run so far only under Rosetta 2 and never timed: [`docs/X86_PORT.md`](docs/X86_PORT.md).
The ViT forward's matmuls run through it: `test_vit` went from
67.5 s of user time to 2.8 s, the embedding norm moved in the 8th significant
digit, and the cosine against PyTorch did not move at all (0.999999919). On an
ISA without a written kernel it delegates to the reference — a "portable
optimized" path nobody measured would be a claim, and this repo ships
measurements.

**`mha.c`** — the second stage-02 kernel: bidirectional fp32 attention, written
because a profile pointed at it and not because attention is the glamorous op.
It softmaxes a **strip of four query rows at a time**, which is what makes the
tiling pay: each key row loaded feeds four score accumulators, and each value
row loaded feeds four output rows. Sixteen accumulators at both ends, for the
reason `gemm.c` gives at more length. Gated against `tc_ref_mha` in `test_mha`
(4643 checks: every strip and tail path, each of `head_dim`'s three walks,
multi-head strides, golden vectors, bit-stable reruns, a scratch canary, the
same bits on pools of 2, 3 and 8 threads with the canary past each pool's
scratch intact, and scores driven past fp32's exp range so a dropped
max-subtraction fails outright rather than drifting). Its tolerance is **8e-7 absolute against a measured
7.45e-8**, far tighter than the GEMM's, and that is a design property rather
than luck: the softmax is computed in the reference's own order and precision,
and the value accumulation sweeps keys ascending as the reference does, so the
only reassociation in the kernel is in the score dot products. It needs more
scratch than the reference — a strip per thread, not a row — so it exposes
`tc_mha_scratch_floats(T, n_threads)` and the caller sizes its arena from that
rather than assuming.

**`tc_linear_q`** (in `gemm.c`) — the stage's actual point: a linear whose
weights stay in the blocks the file stores, so a Q8_0 matrix occupies 8.5 bits
a weight in memory, a Q6_K one 6.56 and a Q4_K one 4.5, and each is read at that size. Each
chunk decodes only what it is about to use. For a GEMV (an LM's decode, M < 4)
every weight is decoded in registers and consumed by the FMA that needs it; for
M ≥ 4 a 4-row panel is decoded once into a per-thread L1 scratch and swept
against every row of x by `tc_gemm`'s own tile. A Q4_K weight is decoded as
one `fma(q, d·sc, −dmin·m)`: `d·sc·q` is exact, so that rounds once, where the
reference's subtraction does; a Q6_K weight is `(d·sc)·q` and does not round.
Because every decoded weight is exact and both
paths add in the fp32 kernel's order, the result is the same bits as
`tc_linear` on the dequantized matrix — gated with `memcmp`, beside the real
gate against `tc_ref_linear_q` (6e-6 of Σ|x·w| against a measured 4.8e-7 for
Q8_0, 4.6e-7 for Q4_K, 4.4e-7 for Q6_K, 3.4e-7 on real Llama blocks) and the usual `memcmp`
across pools of 1, 2, 3, 4 and 8 threads.

```
$ ./build/tc-flops    # MEASURED 2026-12-12, median of three runs on a quiet machine (d0f5214)
  tc_linear_q — Q8_0 weights (8.50 bits each), decoded inside the loop
    GEMV [1,4096] x [14336,4096]^T, 1 thread   21.19 GFLOP/s   11.3 GB/s of weights = 18.2% of 62.0
    GEMV, 8 threads                   98.03 GFLOP/s   52.1 GB/s of weights = 84.0% of 62.0
    GEMM [257,1024] x [4096,1024]^T, 1 thread  82.91 GFLOP/s  81.2% of peak, 0.99x tc_gemm fp32
    GEMM, 8 threads                  371.96 GFLOP/s  74.9% of peak, 0.99x tc_gemm fp32
  tc_linear_q — Q4_K weights (4.50 bits each), decoded inside the loop
    GEMV [1,4096] x [28672,4096]^T, 1 thread   17.50 GFLOP/s    4.9 GB/s of weights =  7.9% of 62.0
    GEMV, 8 threads                   82.33 GFLOP/s   23.2 GB/s of weights = 37.3% of 62.0
    GEMM [257,1024] x [4096,1024]^T, 1 thread  81.83 GFLOP/s  80.4% of peak, 0.98x tc_gemm fp32
    GEMM, 8 threads                  373.63 GFLOP/s  76.7% of peak, 1.00x tc_gemm fp32
  tc_linear — fp32 weights, the same GEMV, for the bytes the blocks save
    GEMV [1,4096] x [4096,4096]^T, 8 threads   57.2 GB/s of weights = 92.2% of 62.0
```

Three things there. **The GEMM does not care**: at 257 rows the decode is
1/257 of the work and both formats run at the fp32 kernel's rate, 0.98–1.00x,
in about a quarter and a seventh of its memory. **The Q8_0 GEMV is bandwidth-bound on
the chip**: 52 GB/s against the fp32 stream's 57, so its 3.76x fewer bytes are
nearly all speedup — ~49 G weights/s against ~14. **The Q4_K GEMV is not**: 23 GB/s,
37% of the roof, ~41 G weights/s — *slower per weight than Q8_0* although it
reads half the bytes. Both decodes are SIMD-throughput-bound on one core (cpu/wall
1.00; Q8_0 is ~18 SIMD ops per 16 weights, DERIVED ~11.4 G weights/s at 4 a
cycle against a measured 10.6; Q4_K adds the nibble split and a scale unpack per
sub-block, 8.7 measured), and eight cores — four of them efficiency cores — buy
4.6–4.7x of that, which covers Q8_0's bytes and not Q4_K's. So with fp32
activations Q4_K buys *capacity*, not decode speed, on this M1: for an 8B model
~0.2 s of GEMV per token (DERIVED, 8e9 weights / 41e9) against a 12.6 tok/s
bandwidth roof. The known way past it is integer dot products against
activations quantized per block — what llama.cpp does — which changes the op
and would need its own accuracy gate; it is listed in Next rather than done.
`tc-flops` prints the same lines for Q6_K, on a 64 MiB [20480,4096] matrix; that
kernel is newer than the quiet runs above, so it has no number here yet.

**`pool.c`** — the threading layer: workers that run one job at a time, split
into chunks any thread may claim from an atomic counter. Claimed, not assigned,
because the M1 has four performance and four efficiency cores and the kernels
run several times faster on the former; a static split would leave the fast
cores idle while the slow ones finished. The result is still deterministic —
only the timing is not — because every kernel on it partitions output elements
and never a reduction, which is what ARCHITECTURE.md §1 was written to allow.
Workers spin on a generation counter for ~100 µs between jobs and then sleep on
a condition variable, so an idle pool costs nothing; the caller takes the
mutex on every dispatch so a wake can never be lost between a worker's check
and its wait, and waits for every worker to check in before returning, which
is what makes the next job's fields safe to write. A dispatch of eight empty
chunks is a MEASURED 1 µs (0.98–1.01 over three quiet runs; 2.0 on a loaded machine). `NULL` is a valid pool everywhere one is accepted
and means "run inline": every kernel's single-thread path *is* its threaded
path with one claimant, not a second code path. Gated by `test_pool` (every
chunk once, results visible, tids in range, the sleep/wake path exercised) and
by `make TSAN=1 test`, which sees the orderings a passing run merely got lucky
on.

**`dequant.c`** — the seam between whatever type a file stores and the fp32 the
kernels take. F32 is a pointer into the mapping and costs nothing; F16 is
converted once into the arena. Q8_0, Q4_K and Q6_K convert here too, but for a block type
this is not the forward's path — converting a whole tensor costs `params × 4`
bytes whatever it was stored as, which is the entire memory win thrown away.
It is the other half of the quantized kernels' gate.

**`quant.c`** — the definition of a quantized linear: `tc_ref_linear_q`, a
Q8_0, Q4_K or Q6_K weight matrix times fp32 activations, reading the 34-, 144- or
210-byte blocks in place — one weight decoded per multiply, element-indexed so it reads
like the format description. Every Q8_0 weight is exact in fp32 (an f16 scale times an int8 is
at most 19 significant bits), so the reference computes exactly the products
"dequantize, then `tc_ref_linear`" computes, in the same order. It is still not
bit-identical to that at `-O2`, and the reason is worth knowing: the compiler
vectorizes `tc_ref_gemm`'s multiplies and rounds each product before adding it,
but fuses the multiply-add in this loop. At `-O1` the two agree to the bit.
So the gate is a tolerance on the scale that rounding lives on — |Δ| over
Σ|x·w| — at 8e-7 against a measured 8.2e-8. Its reading of the format was
checked once against ggml's own writer: a synthetic F32 model quantized by the
`llama-quantize` that ships with Ollama gave 671,744 Q8_0 weights whose every
scale and code matched a re-derivation of ggml's quantizer, and Q4_K weights
that decode back to the originals at 0.072–0.080 relative RMS — what 4.5 bits
should leave, where a wrong nibble order measures ~1.4 (a session check, not a
committed gate — it needs that binary).

Q4_K is the format with something to get wrong: eight sub-blocks of 32, each
with a 6-bit scale and a 6-bit min packed into 12 bytes whose top bits belong
to other sub-blocks, and nibbles split low/high across 64-weight groups. The
unpacking exists once (`tc_q4_k_scale_min` in `quant.h`) and is held to an
*encoder* written separately from ggml's packing rule, on every code in every
slot. On real data — `TC_REAL_GGUF=<a Q4_K_M file> ./build/test_quant`, opt-in
because the file is 4.6 GiB — two Llama-3.1-8B tensors decode to finite weights
with sd 0.024–0.027, and all 24,576 of their superblocks carry the fingerprint
ggml's quantizer leaves: the largest of the eight scale codes is exactly 63,
because it stores d as the largest scale over 63. A misread of the high bits
would leave that true in ~12% of them.

Q6_K — the other type in a Q4_K_M file: `attn_v`, `ffn_down`, `output` — has no
mins and no packed scales, and hides its trap in the codes instead: q is six
bits, the low four in one array and the top two in another, where one byte
serves four weights 32 apart. Its weight, `(d·sc)·q`, needs at most
11 + 7 + 5 = 23 of fp32's 24 bits, so it never rounds — checked exhaustively
over one binade of d, not argued. The layout is ggml's definition as written
down in `quant.h`; what checks it is an encoder transcribed from the quantizer's
side, and then, on the same opt-in real file, four things this repository did not
write: all 33 Q6_K tensors span exactly 210 bytes a superblock to the next
tensor's offset; every superblock read holds the scale code −128, and every
sub-block's extreme code sits at the negative end of q, as ggml's quantizer
leaves them (74–90% under four plausible misreadings); and the per-column RMS of
a layer's `attn_v` tracks that of its Q4_K `attn_q` (|r| 0.69), which a permuted
row does not (0.39 at best).

**`vit.c`** — the CLIP vision transformer forward pass, end to end: patch embed,
24 pre-LN blocks, CLS pooling, projection. On BioCLIP-2 (ViT-L/14) the
embedding's cosine against PyTorch is **0.999999919** in fp32, gated at five
taps, and on a pool of every CPU the five taps and the embedding are gated
bit-identical to the single-thread run. The ops still on reference kernels —
norms, GELU, the residual adds — are called unchanged on row ranges, one per
pool chunk; no reduction crosses a row, so that cannot move a bit either. The architecture — activation, pooling, LayerScale, eps, tensor order —
was probed off the checkpoint, and the loader refuses a file that does not
record it.

**`tc-bandwidth`** — measures memory bandwidth, so the roofline stops resting on
a spec sheet. Read, copy and triad over arrays far larger than every cache;
pages locked so the compressor cannot touch them; P and E cores steered by QoS
and the placement checked per thread; every pass verified.

```sh
make bandwidth                 # ./build/tc-bandwidth: sweep P, E and all cores
./build/tc-bandwidth --mib=256 # bigger arrays; the result should not move
```

On this M1 (2026-09-11, AC power): the best read is 61.2–62.4 GB/s over four
runs, 90–91% of the spec, and one P core alone reaches 59.7–62.3. The run also
found that the obvious P/E control silently fails — a thread waiting in
`pthread_join` lends its QoS to the thread it waits on, lifting a "background"
worker onto a P core — so the tool polls instead, and says so in its header.

## Notes on the type table

Block sizes are the on-disk ggml layouts. Q4_K is a 256-element superblock:
2 (`d`) + 2 (`dmin`) + 12 (6-bit scales and mins) + 128 (nibbles) = 144 bytes,
i.e. 4.50 bits per weight. The `IQ*` and `TQ*` families are deliberately absent —
this engine will never read them, and guessing a block size would turn an
unsupported file into silently wrong tensor offsets. Unknown types report
`UNSUPPORTED` and `nbytes == 0`.

The reader assumes a little-endian host (both targets are). A big-endian GGUF is
detected by its reversed magic and rejected by name rather than misparsed.

GGUF array elements sit at whatever file offset they land on and are *not*
naturally aligned, so values are copied out with `memcpy` rather than cast.
On arm64 a cast happens to work; it is still undefined behavior, and UBSan
flags it.

## The image-encoder path

`tools/export_vit_gguf.py` exports an open_clip ViT to GGUF plus reference
activations. It hashes the config and the weights against `tools/model-pins.json`
first, and then reads those two local files and nothing else: open_clip gets a
directory that holds only them, the network is refused from that point on, and
every exported tensor is compared with the verified file before anything is
written. (Given the repo name, open_clip asks the hub for `main` again, which
is how a checked revision and a loaded one can differ.) `--config-only` needs
no torch and answers the architecture question from the hub, at the pinned
revision and with the config's hash checked:

```
$ .venv/bin/python tools/export_vit_gguf.py --config-only
  layers 24 · width 1024 · heads 16 · ffn 4096 · patch 14 / image 224
  tokens 16x16 + 1 CLS = 257 · projection dim 768 · parameters 303,966,208
    fp16 607.9 MB   Q8_0 323.0 MB   Q4_K 171.0 MB
```

**`image.c`** — the other half of the encoder path: pixels to the tensor
`tc_vit_encode` takes. It is not "a bicubic resize", it is *PIL's*, ported from
`Resample.c` — 22-bit fixed-point coefficients, the accumulator started at 2^21
so the final shift rounds half up, a clip to a byte after **every** pass, filter
support scaled by the downsample factor, and a pass skipped outright when its
dimension does not change. Then torchvision's centre crop (round-half-to-even
offsets) and `ToTensor`+`Normalize` in fp32, sub then div, in that order.

Going that far is not perfectionism. PIL resamples 8-bit images in fixed point
and clips between passes, so a float bicubic lands up to 1/255 per channel away;
divided by a CLIP std of ~0.26 that is ~1.4e-2 in tensor space — about **500x
the 2.5e-5 that f16 weights cost on the embedding**. Measuring that f16 cost is
why this engine exists, so a preprocessing mismatch of that size would not look
like a bug, it would look like a quantization result. Hence the gate is equality:

```
$ ./build/test_image
   6 cases, gated byte-for-byte against PIL
     noise_land     64x48  -> resize  42x32  -> crop 32  + tensor
     photo         320x240 -> resize 298x224 -> crop 224  + tensor
   contract: sizes, refusals, exhaustion
   70 checks ok
```

The fixture generator asserts, before writing anything, that its own PIL+numpy
reference equals the transform `open_clip` actually builds — so the fixture
cannot drift from the library it stands in for.

**`ppm.c`** — the last mile, and deliberately the smallest one. No JPEG or PNG
decoder is coming: those are a lot of attack surface for a step that is not the
research question. Binary Netpbm needs no library, so conversion is whatever the
machine already has (`magick`, `ffmpeg`, `sips`) and the engine parses a 15-byte
header. Strictly — including the rule that exactly **one** whitespace byte
separates the header from the raster, because skipping "all whitespace" there
eats the first pixel of any image starting with 0x20 and shifts every row after
it, which still looks almost right. `tests/fixtures/photo.ppm` holds the same
pixels as the `photo` fixture inside `image.gguf`, so the decoder is gated
against them byte for byte rather than against a hand-written 2x2.

**`tc-encode`** — a photograph in, an embedding out: the first path through the
engine that starts from a file rather than a fixture.

```
$ ./build/tc-encode bioclip2-vit-l14-f32.gguf tests/fixtures/photo.ppm --threads=8 --repeat=41
  320x240 RGB -> resize 298x224 -> crop 224        (1.4 ms)
  encoding, tc_gemm matmuls + tc_mha attention on 8 threads, reference norms and GELU...
  embedding[768]  norm 46.252588  (2.84 s wall, 4.40 s cpu — the first forward faults the mapping in)
  40 more forwards: 0.521 s best (4.10 s cpu, 7.9x), 0.528 s worst, all bit-identical

$ ./build/tc-encode bioclip2-vit-l14-f32.gguf tests/fixtures/photo.ppm --threads=1 --repeat=11
  10 more forwards: 2.243 s best (2.24 s cpu, 1.0x), 2.307 s worst, all bit-identical

$ ./build/tc-encode bioclip2-vit-l14-f32.gguf tests/fixtures/photo.ppm \
      --compare bioclip2-vit-l14-f16.gguf
  the cost of that file's precision, on this image
    cosine      0.999999755
    max |delta| 4.204e-03
    norm ratio  0.999946
```

The first forward is mostly **not compute**: it faults the 1.1 GiB mapping in
from disk, and on an 8 GiB machine that varies run to run because the pages do
not all stay resident — which is what `--repeat` is for, and why the "worst"
column exists. CPU time is printed beside wall time because the two disagree
here for reasons that look alike from outside: a mapping that did not stay
resident, or a thread the OS parked under load (on the loaded machine of
2026-11-06 a one-thread worst was 5.3 s for 2.3 s of CPU). With a pool the ratio is also the parallelism
achieved — 7.9x of CPU for a 4.3x wall speedup, the difference being the four
efficiency cores burning seconds for less work, and the workers' spin. The
compute figures, MEASURED 2026-12-12 on a quiet machine (`d0f5214`, the commands
above): **2.24 s on one thread, 0.52 s on eight** (best of 10 and of 40 resident
forwards; the 40 spread 0.521–0.528), 0.79 s on four, from 2.88 s before `tc_mha`
and 67.5 s before any stage-02 kernel. The embedding's bits were identical
across every forward of every run, which the tool checks and would refuse to
print otherwise.

The f16 cost this comparison exists to measure has now survived **two** kernel
swaps without moving: cosine identical at 0.999999755 both times, max |Δ|
4.212e-3 → 4.207e-3 → 4.204e-3 across scalar, `tc_gemm`, and `tc_gemm + tc_mha`.
That is the point of gating kernels instead of trusting them — the f16 cost is a
property of the weights, and it stayed one while the kernels under it changed by
34x and 5.5x.

`--compare` exists because the accuracy gate runs against the **F32** export on
purpose, so its tolerances mean "kernel bug" rather than "f16 rounding". That
leaves the cost of f16 unmeasured, and an unmeasured cost quietly becomes a
hidden allowance. So it gets encoded twice and printed. One image is an order of
magnitude, not a result — the result is top-1/top-3 over a real label space,
which is what stage 02 is for.

Fixtures are written as GGUF too, so the C tests read them with the loader that
already exists rather than a second file format. `tools/gguf_writer.py` is a
pure-Python mirror of `src/gguf.c` — writing with one and reading with the other
round-trips the format through two independent implementations.

## The language-model path

**`tokenizer.c`** — text to token ids and back: byte-level BPE for the Llama-3
family. Vocabulary, merges, token types and the pre-tokenizer's name are read
from the GGUF, and a file that lacks one of them, or names a pre-tokenizer other
than `llama-bpe`, is refused. The split pattern uses `\p{L}`, `\p{N}` and `\s`,
which no libc regex has, so it is hand-written over the range tables in
`src/unicode_tables.h`. Those tables are the classes of **Unicode 15.0.0**, and
that version is part of the tokenizer's definition (`tc_tok_unicode_version()`):
a code point assigned later is of no class here, not a letter and not a number,
whatever a later Unicode made of it. The merges run on a heap that is gated
against the plain definition, `tc_ref_bpe`.

Why a version, and why that one. Which code points are letters depends on the
Unicode version, and everything that runs this pattern carries another:

| what runs the pattern | its Unicode version | how that is known |
|---|---|---|
| tiktoken 0.4.0: the reference tokenizer of the Llama 3 family, in the release the reference code of Llama 3 pins | 15.0.0 | MEASURED 2026-12-26 by running it (`tools/measure_tiktoken_classes.py`): asked for the class of each of the 1,112,064 scalar values, it gives this engine's table on every one, 0 differences; the same reading differs from the data files of 14.0.0 on 4,388 code points, of 15.1.0 on 622, of 16.0.0 on 5,004. The binary is the macOS arm64 wheel for CPython 3.10 from PyPI, which names `regex-syntax` 0.7.1 inside |
| tiktoken, its other releases up to 0.7.0 (the reference code of Llama 3.1 names no version) | 15.0.0 | DERIVED: it keeps no lock file, so a wheel has the Rust `regex-syntax` tables of its build day, and those are 15.0.0 from 0.6.28 (2022-11) to 0.8.4 (2024-06) |
| tiktoken 0.8.0 (2024-10) to 0.14.0 | 16.0.0 | DERIVED the same way: `regex-syntax` 0.8.5 to 0.8.11 |
| Hugging Face `tokenizers`, which ran the pattern on Oniguruma up to 0.23 | 14.0.0 up to 0.21.0 (2024-11), 16.0.0 by 0.21.4 (2025-07) | read: the lock file of its Python binding names `onig` 6.4.0, whose bundled Oniguruma says 14.0.0, and later 6.5.1 |
| llama.cpp | 15.1.0 | MEASURED: letters and numbers of its `src/unicode-data.cpp` equal the 15.1.0 data files at every commit of that file from 2024-05-09 to 2026-12-21; its generator reads whatever is latest |
| the Python `regex` package, 2026.9.3 as pinned here | 17.0.0 | MEASURED: equal to the 17.0.0 data files; 18.0.0 from its next release |

A model knows the pieces its training text was cut into. The reference code of
Llama 3 (2024-04) and of 3.1 (2024-07) came out while every tiktoken build
classed by 15.0.0, so that is the version here, and it stays: a table that
follows a package moves with each of its releases, and one that follows another
engine moves when that engine regenerates its own. All of the sources were read
on 2026-12-25 and are listed at `UNICODE_VERSION` in
`tools/gen_unicode_tables.py`. One release was then run, 0.4.0, on 2026-12-26,
and that row is MEASURED. The rows that say DERIVED are not: no other tiktoken
build was run, and which build cut the training text is not published.

How much it matters: little, and only at the edges. MEASURED on the Llama 3.1
vocabulary: of its 126,648 tokens that are whole UTF-8, none holds a code point
newer than Unicode 7.0, so a newer character is always encoded as its bytes,
under every table. Its class decides only which neighbours share a piece with
it. `U+2EC37` (assigned in 15.1) followed by `'s` ends in `'` and `s` here
(ids 6, 82) and in `'s` (596) for an engine on 15.1; `1`, `U+10D40` (a digit
since 16.0), `234` ends in `234` (11727) here and in `2`, `34` (17, 1958) for an
engine on 16.0 or later; `a`, `U+2EC37`, `b` has the same ids everywhere.

The table is made from the `regex` package, which is asked for `\p{L}`, `\p{N}`
and `\s` one code point at a time (`tools/gen_unicode_tables.py`). The package
has no Age property to ask for an older version, so the 10,615 code points
first assigned in 15.1, 16.0 and 17.0 are listed in the generator, from the
public `DerivedAge.txt`, and taken out: 9,568 letters and 93 numbers. MEASURED:
what is left equals the Unicode 15.0.0 data files on every code point
(`--verify-ucd`, the one mode that fetches anything, and it refuses a file
whose SHA-256 is not the one written beside it). Python's own Unicode database
is not the source: its `str.isspace()` accepts U+001C to U+001F and `\s` does
not.

Before the split, the text is cut at special tokens, and the type a file gives a
token decides who may write it. A **control** token (type 3) such as `<|eot_id|>`
is recognised only when the caller asks, so text from outside cannot spell one.
A **user-defined** token (type 4) is recognised always, asked or not: that is
what the format means by the type, a string the model's author added to the
vocabulary to be written in text. When spellings overlap, the longest is looked
for first over the whole text, and the lower id among equal lengths. This is the
rule llama.cpp publishes (`src/llama-vocab.cpp`, `tokenizer_st_partition`);
`src/tokenizer.h` says where this engine departs from that engine, and why. A
file with a token of any other type (unknown, unused, byte) is refused. A
Llama-3.1 vocabulary has 128,000 normal tokens, 256 control tokens and no
user-defined one, so none of its ids moved when this rule came in.

The gate is equality of splits and ids, and a byte-exact round trip
(`test_tokenizer`, 1549 texts on a 448-token vocabulary trained for the fixture).
The expected values come from the published pattern run by the `regex` package
on the text as Unicode 15.0.0 reads it, and from the merge loop of open_clip's
own tokenizer, not from a port of this code. With `TC_REAL_GGUF` set to a
Llama-3 file the same check runs on the real 128,256-token vocabulary: 347
texts, 7,540 ids, all equal. The texts include U+001C to U+001F and code points
on both sides of the definition: letters and digits first assigned in 14.0 and
15.0, which have their class, and in 15.1, 16.0 and 17.0, which have none.

Special tokens have texts of their own, each encoded twice, as a caller who asks
for control tokens gets it and as text from outside is read: 295 on the fixture
vocabulary, with user-defined tokens at the start, at the end, next to each
other, next to whitespace, inside words and inside the spelling of a control
token; 319 on a second vocabulary whose special tokens overlap one another; and
141 on the real vocabulary. The expected ids are the published rule written as a
list of fragments in the generator, which is not how the C code does it, and
five texts also carry the ids another engine gave. With the rule this tokenizer
had until 2026-12-25 (special tokens only on request, the leftmost first) 364 of
these checks fail.

The tables have their own gate. The fixture carries the three classes and the
case-insensitive contraction suffixes, and the test reads the class of each of
the 1,112,064 code points off the splitter and requires the same one: 136,104
letters, 1,831 numbers, 25 whitespace. Table and fixture both start from the
package and leave out what 15.0.0 had not assigned, and they learn what that is
from two places: the table from the list in its generator, the fixture from the
character database of the Python that writes it, which is Unicode 15.0.0 in
Python 3.12 and is refused when it is another. So the gate is a check of that
list too. The version itself is written three times, in the table, in the
fixture and in the test, and the three must agree.

Controls (MEASURED 2026-12-25, the new test on other tables): the 17.0.0 table
this engine had before fails 804 checks, with 9,568 letters and 93 numbers in
the wrong class; a 15.1.0 table, which is llama.cpp's, fails 38, with 622
letters. Seven tables with one planted fault each are each caught: a letter and
a digit of a later version added, a letter and a digit of 15.0 dropped, one
separator made whitespace, the version string alone changed, and one range lost
from the generator's list (two letters).
Going from 17.0.0 to 15.0.0 changed the expected ids of 28 of the 343
real-vocabulary texts that both fixtures have, and of 2 of the 1545 on the
fixture vocabulary, where 792 are split differently. `make tables-check`
compares the header with the definition directly; the generator refuses any
`regex` version but the pinned one, and refuses, with no flag to skip it, a
package whose Unicode is newer than its list accounts for.

The table has moved twice, both times on 2026-12-25. Until then it was Python
3.10's (Unicode 13.0.0, and four whitespace characters too many); then the
package's, whole (17.0.0); now 15.0.0, for the reason above.

The tokenizer of the model's own library was then run, once (MEASURED
2026-12-26, `tools/measure_tiktoken_classes.py`). tiktoken 0.4.0 was given the
published pattern and asked the three questions `test_tokenizer` asks this
engine, for each of the 1,112,064 scalar values: is it a letter, a number,
whitespace. Its answers are `src/unicode_tables.h` on every one: 136,104
letters, 1,831 numbers, 25 whitespace, 0 differences. The three constructs the
pattern builds from those classes (`[^\s\p{L}\p{N}]`, `[^\r\n\p{L}\p{N}]`,
`\S`) agree with them on every code point, and the contraction suffixes are the
9 of one letter (U+017F among them) and 12 of two that the fixture holds this
engine to. Held against the public data files, what it showed is Unicode 15.0.0
and no neighbour:

| Unicode data files | code points tiktoken 0.4.0 classes differently |
|---|---:|
| 14.0.0 | 4,388 (4,348 letters, 40 numbers) |
| 15.0.0 | 0 |
| 15.1.0 | 622 letters |
| 16.0.0 | 5,004 (4,924 letters, 80 numbers) |

The same script on other tables (controls): the 15.1.0 table differs on those
622, the 16.0.0 table on those 5,004, and a table with two planted faults on
those two. What was run is one binary, the wheel
`tiktoken-0.4.0-cp310-cp310-macosx_11_0_arm64.whl` from PyPI (SHA-256
`450d5048…963c1285`, whole in the script), built 2023-05-07, on CPython 3.10.0;
it names fancy-regex 0.10.0, regex 1.8.1 and regex-syntax 0.7.1 inside. The four
Linux x86_64 wheels of that release name the same three crates (read, not run).

The script is not part of `make` and tiktoken is not a dependency of this
repository: it is installed by hash into a throwaway environment, as the
script's first lines say, and run with the network cut. About 40 s.

What that does not show: ids. tiktoken was asked for splits, with a vocabulary
made for the asking, not for the ids of the Llama 3 vocabulary, so the merges
were **not** compared with it. And it is one release: that the others up to
0.7.0 class the same way, and that the training text was cut by such a build,
stay DERIVED.

One other engine was asked, once, on 2026-12-25 (MEASURED in a working session;
the harness is not in this repository): a llama.cpp server build, over 8,351
texts chosen to be dense in the doubtful characters, on the fixture vocabulary
and on the real one. Three differences came out of it, and every text that
differed has one of them:

- U+001C to U+001F and the Unicode 14 and 15 letters and numbers. That was the
  old table, and the table above removes it.
- Code points first assigned in Unicode 16.0 and 17.0: 8,946 letters and 93
  numbers. That build classes them as "other": its tables are Unicode 15.1.0.
  The table of that afternoon followed the `regex` package (17.0.0), so the two
  engines split a text with such a character differently: 121 of the 8,351
  texts. Which side the original tokenizer takes was not known then. Neither:
  it classes by 15.0.0 (the table above; MEASURED on tiktoken 0.4.0 the day
  after). The table is 15.0.0 now, and the third measurement below is what is
  left.
- User-defined tokens (type 4). This tokenizer recognised them in text only when
  the caller asked for special tokens; that build recognises them always. A
  Llama-3.1 vocabulary has none, the fixture's has some. The rule above removes
  it.

After both changes the comparison was made again, the same way (MEASURED on
2026-12-25; the harness is still not in this repository). Texts whose ids differ
from that build's, as plain text and with control tokens asked for; "first" is
the first measurement, taken before the table and before this rule:

| texts | fixture vocabulary | real vocabulary |
|---|---|---|
| the 222 with special tokens | 0 and 0 (first: 14 and 9) | 2 and 2 (first: 34 and 34) |
| the fixture's own special texts | 0 and 0 of 295 | 0 and 0 of 141 |
| the 319 on the overlapping vocabulary | 0 and 0 | |
| the 8,351 varied texts, plain | 4 (first: 41) | 121 (first: 590) |

Of the 14 and 9, five were user-defined tokens and went with this rule; the rest
went with the table. The real vocabulary has no user-defined token, so its
numbers moved with the table alone. Every text that still differed held a letter
or number assigned after Unicode 15.1, which is the second difference above.
The source of that build was not established: the rule was read from
llama.cpp's master branch of the same week, and on every point measured the
build behaves as that source reads.

Then the table went from 17.0.0 to 15.0.0, and the comparison was made a third
time (MEASURED on 2026-12-25, the same texts and the same build; the harness is
still not in this repository). This engine was built three times: with the
17.0.0 table, with the 15.0.0 table it has now, and with a 15.1.0 table as a
control. Differences from that build:

| | 17.0.0 table | 15.0.0 table (now) | 15.1.0 table (control) |
|---|---|---|---|
| code points classed differently, of the 1,112,064 | 9,039 | 622 | 0 |
| the 8,351 varied texts, real vocabulary | 121 | 1 | 0 |
| the 8,351 varied texts, fixture vocabulary | 4 | 1 | 0 |
| the 222 with special tokens, real vocabulary | 2 and 2 | 1 and 1 | 0 and 0 |
| the 222 with special tokens, fixture vocabulary | 0 and 0 | 1 and 1 | 0 and 0 |

The control says what that build is: with a 15.1.0 table this engine gives its
ids on every text and for every code point. So the whole difference between
the two engines is now the 622 ideographs of CJK extension I, U+2EBF0 to
U+2EE5D, which Unicode 15.1 assigned: letters there, of no class here, and
(DERIVED, above) of none in the tokenizer the models were trained with. 104 of
the 8,351 texts hold one of them; in 103 of those both engines still give the
same ids, and the one that differs has U+2EC37 before `'m`. The difference did not only shrink, it moved: the same
text is in the 222, which had no difference on the fixture vocabulary before.
The fixture's own special texts and the overlapping vocabulary were not asked
again; they hold no character newer than Unicode 1.1.

Two more differences are known from that source and were not removed, because in
both this engine is the stricter one (`src/tokenizer.h` has the list):

- That build looks every split piece up among all tokens, so plain text can
  become a control token there when the split leaves the token's spelling whole.
  MEASURED on a scratch vocabulary with a control token spelled `<|>`: the plain
  text `a<|>b` came back as that token between `a` and `b`. Here it cannot.
- That engine strips whitespace beside some special tokens, chosen by the
  model's name. Nothing in the file says so, and this engine does not do it.

**`lm_ops.c`** — the reference ops the family needs beyond `ops.c`: RMSNorm,
SwiGLU, rotary embedding, and causal grouped-query attention over a key/value
store. Causality is not a mask: a query is handed only the keys it may see.

**`lm.c`** — the forward: token ids in, logits out. Matmuls go through the
stage-02 kernels, and Q8_0 and Q4_K weights are read from the mapping in place;
the other ops are the reference kernels, called on row ranges (and on single
attention heads) across the pool. Every hyperparameter is read from the file.
The loader refuses a missing key, a `llama.*` key it does not know, a tensor of
the wrong shape, and a tensor it would not read, because each of those means the
file asks for other arithmetic than this forward does.

The gate (`test_lm`) is max |Δlogit| < 1e-4 against a float64 torch forward, on
two tiny random-weight models that between them take every branch of the loader:
measured 1.3e-5 on the stage-02 kernels and 1.7e-5 on the scalar reference, on
logits up to 19. The result is memcmp-identical on pools of 1, 2, 3 and 8
threads, and Q8_0 and Q4_K weights give the bits of their own decoded values.

A prompt goes in many tokens at once (**prefill**) and generation feeds one token
per call (**decode**). Both are the same function; keys and values of every
position so far stay in a fixed-size fp32 cache that the caller owns, and
lowering `n_past` rewinds it. On the scalar reference kernels, a sequence cut
into calls in any way gives the bits of the whole sequence, which is how the
cache is gated. On the stage-02 kernels it does not, because the GEMM reduces a
row differently in a 4-row tile than alone; there the cut moves a logit by at
most 1.5e-5, against the same 1e-4 bound.

What that does not show: the reference's block wiring was written for this
repository, so a shared misreading of the format would pass. Three things were
checked on a real Llama-3.1-8B file instead, without running it (`TC_REAL_GGUF`):
all its keys and all 292 tensors are the ones the loader expects, the size of its
q rows follows the adjacent-pair rotary layout, and its `rope_freqs` table is the
published Llama 3.1 rule applied as a divisor. The loader accepts that file,
Q6_K included (`test_lm` prints `real checkpoint: loads`), and no forward has
been run on it. **No real model has been run.**

The same fixture model was also given once to a llama.cpp server build on its
fp32 path (MEASURED on 2026-12-25 in a working session; the harness is not in
this repository, so this is a measurement and not a gate). Over 39 prompts of 1
to 256 tokens and ten greedy runs of 32 tokens, the largest difference in
log-probability over the whole vocabulary was 3.8e-5, and the greedy token was
the same at every one of 359 positions. Against a float64 torch forward the two
engines were 2.3e-5 and 2.9e-5 away. With flash attention switched on, that
server is 3.8e-2 to 5.7e-2 away from both, so the comparison holds only for its
fp32 path. A random-weight model of width 64 says nothing about a real one.

**`sampler.c`** — logits to one token. Greedy at temperature 0, the lowest id on
a tie. Otherwise temperature first, then the shortest most-likely prefix whose
mass reaches top-p, then one draw from a splitmix64 stream, so a run repeats from
its seed. Some engines apply the two the other way round, which is a different
distribution for the same numbers. A NaN logit is refused rather than sampled
around. Gated in `test_sampler` against the published splitmix64 sequence,
hand-computed distributions, and a full sort on 4000 random cases.

**`json_mask.c`** — holds generation to one JSON object. A byte-level acceptor for
RFC 8259 decides, for each token of the vocabulary, whether the text would still
be the start of a valid object; the sampler then never sees the others. It also
counts the bytes needed to finish, and near the token limit it allows only tokens
that leave room to close, so a run that starts with two tokens or more always
ends in a complete object. Once the object is closed, the only tokens allowed are
the ones that end generation, all of them. It knows JSON and no schema. Gated in
`test_json_mask` against the verdict of Python's `json` on 4030 strings, and by
240 runs of a random-weight model, all complete.

**`tc-generate`** — a prompt in, text out. Text goes to stdout; the prefill and
decode rates, the context used, KV-cache bytes per token and peak resident memory
go to stderr. The prompt is used as given: applying a chat template is the
caller's job. If the file does not say whether a BOS token belongs in front, the
tool asks for `--bos` or `--no-bos` instead of guessing.

A run ends at the token limit, when the context is full, or at a token that ends
generation, and a file can have several of those. The tool stops at every one:

- by key: the tokens the file names in `tokenizer.ggml.eos_token_id`,
  `eot_token_id` and `eom_token_id`, each when the file has it;
- by name: a token spelled `<|end_of_text|>`, `<|eot_id|>` or `<|eom_id|>`, the
  three end tokens of the Llama 3 prompt format as its authors publish it, and no
  other name.

The names are needed because a converted file names one end token in a key. The
Llama-3.1-8B file has `eos_token_id` = 128009 `<|eot_id|>` and neither other
key; the names add 128001 `<|end_of_text|>` and 128008 `<|eom_id|>`. Those are
the three ids a llama.cpp server build lists as end of generation for that
vocabulary (`test_tokenizer` holds the set to them under `TC_REAL_GGUF`). Every
end token must be a control token, or the file is refused. The rule is in
`src/tokenizer.h`, and the tool does not ask to be believed: it prints the set
and each reason before the first token, and its last line names the token that
ended the run.

```
  stops at 444 '<|end_of_text|>'        a Llama-3 end token by name
           445 '<|eot_id|>'             the file's eos_token_id; a Llama-3 end token by name
           1 other control token of the file does not end a run
  ...
  stopped after 4 tokens: end-of-generation token 444 '<|end_of_text|>'
```

stdout is text, so a control token the model produces is not written there: its
spelling could not be told from the same characters as text. The summary counts
them and names the first. A user-defined token is text and is written. A
llama.cpp server does the same unless asked otherwise (read from
`tools/server/server-context.cpp`; MEASURED on the one run below in which that
server answered with text and the model had produced `<|begin_of_text|>`: its
text left the token out, and was the same bytes as this tool's).

Until 2026-12-25 the tool stopped at `eos_token_id` alone, wrote the other end
tokens as text and ran on to the limit. `test_generate` runs the tool itself on
the fixture model, whose first choice after the prompt `ryn` is an end token that
no key names; with the earlier tool 9 of its checks fail. Against a llama.cpp
server build, on that model (MEASURED on 2026-12-25 in a working session; the
harness is not in this repository): 153 prompts, greedy, at most 12 tokens. The
server stopped at `<|end_of_text|>` on 20, at `<|eot_id|>` on 63 and at its limit
on 70. This tool generated the same tokens and stopped at the same place on all
153; the earlier tool on 133, running past each of the 20. The server answered
117 of the 153 whole runs with an error about the format of the output, which on
random weights is mostly not UTF-8; those were read one token a request, and at
each end token the server was asked again, unforced, whether it stops there. Of
the 36 it answered, the text is the same bytes as this tool's in 34, and in the
other two it had replaced a byte that is not UTF-8.

Where the stop set still differs from llama.cpp's, read from its source
(`src/llama-vocab.cpp`) and not measured: that engine also ends at about 25
spellings of other model families and at a file's fill-in-the-middle pad, repo
and separator tokens, and it assumes an end token (id 11) for a BPE file that
names none. This tool matches three names, and a file that names no end token
and has none of them stops only at a limit, which the tool says. `--tokens` and
`--json` are as before: 144 `--json` runs gave the same bytes as the earlier tool,
and the object is complete in every one.

```sh
./build/tc-generate model.gguf "The reef is" --bos --tokens=64
./build/tc-generate model.gguf "The reef is" --bos --temp=0.8 --top-p=0.9 --seed=1
./build/tc-generate model.gguf "The reef as JSON:" --bos --json
```

**What a context costs.** The KV cache is fp32 and holds
2 × layers × KV heads × head width × 4 bytes a token, reserved for the whole
context and resident as it fills. For the shape of Llama-3.1-8B (32 layers, 8 KV
heads of 128) that is 262,144 bytes a token, so 2 GiB at 8,192 tokens (DERIVED
from the file's metadata). The context may be anything up to the file's
`context_length`. The weights come on top and are mapped, so they are resident
only as far as memory allows. `tc-generate` prints all of this for the run it
just did, peak resident memory included.

## Next

- [x] Scalar fp32 reference kernels: matmul, softmax, layernorm, gelu
- [x] Golden-vector harness reading `*-fixtures.gguf`
- [x] ViT forward: patch embed → pos → 24 blocks → CLS pool → projection
- [x] **Gate:** embedding cosine ≥ 0.9999 vs the PyTorch reference — 0.999999919
- [x] Measure the bandwidth instead of quoting the spec — 62 GB/s read
- [x] Measure the *other* roof too — 101.8 GFLOP/s on one thread, 487.4 on
      eight (median of three quiet runs); `tc_ref_gemm` sits at 0.52% of it
- [x] Spend the first of that budget: NEON 4x4-tile GEMM, gated against the
      reference — 82–84 GFLOP/s, 80–84% of the one-thread peak, encode
      67.5 s → 2.8 s with the cosine against PyTorch unmoved
- [x] Profile before guessing what is next — `sample` over a warm forward put
      attention at 27% of it and nothing else above 3%
- [x] Spend the second: a 4-row-strip NEON attention kernel, gated against the
      reference at 8e-7 — 46–47% of the one-thread peak, 5.5x the reference,
      forward 2.88 s → 2.21 s, cosine against PyTorch again unmoved
- [x] Spend the third: a thread pool with claimed chunks, both kernels and the
      row-wise reference ops on it — `tc_gemm` at 77% of the 8-thread peak,
      forward 2.24 s → 0.52 s, every tap and the embedding memcmp-identical to
      one thread, TSAN clean
- [x] Quantized kernels: Q8_0 / Q4_K linears that read the blocks in place —
      a reference that is their definition, NEON kernels on the pool gated
      against it and bit-identical to the fp32 kernel on the decoded weights;
      GEMM at the fp32 rate, Q8_0 GEMV at 84% of the bandwidth roof, Q4_K GEMV
      decode-bound at 37%; Q4_K reading checked on real Llama superblocks
- [x] Q6_K: the other type in a Q4_K_M file (attn_v, ffn_down, output) — the
      same definition, kernel and gates, its reading checked on real Llama
      superblocks; every weight type in such a file now has a kernel
- [ ] Q6_K's `tc-flops` lines on a quiet machine
- [x] AVX2 + FMA kernels for the GEMM, attention and the three block formats, gated
      against the reference under Rosetta 2
- [ ] The Linux x86 box: build there, run the gates, measure its two roofs; then a
      VNNI path, which is a different op (`docs/X86_PORT.md`)
- [ ] Q4_K GEMV past its decode: integer dot products against per-block
      quantized activations — a different op, with its own accuracy gate
- [x] Wire `tc_linear_q` into a forward: the LM path reads Q8_0 and Q4_K weights in place
      (`src/lm.c`), gated on fixture models
- [ ] A quantized ViT export through `tc_linear_q`, and the LM forward on a real checkpoint
- [x] Preprocessing: PIL's bicubic in 22-bit fixed point, centre crop, CLIP
      mean/std — gated at **byte equality** against PIL, 70 checks
- [x] A decoder, so a real photograph can get in: P6/P5 (PPM/PGM), and
      `tc-encode` — decode → preprocess → encode, from a file on disk
- [ ] Prototype classifier + roster filter
- [ ] **Result:** top-1/top-3 as a function of encoder weight precision
- [ ] *Deferred by design:* a tensor descriptor and op dispatch — the reference
      kernels take raw pointers so the indexing stays checkable; the descriptor
      arrives when a graph needs it (see `src/ops.h`)
- [x] BPE tokenizer for the Llama-3 family, gated at equality
- [x] The causal-LM forward: RMSNorm, RoPE, grouped-query attention, SwiGLU,
      logits within 1e-4 of a float64 torch reference on two tiny models
- [x] A static KV cache, prefill and decode split and timed apart
- [x] A sampler: greedy, then temperature and top-p from a fixed seed
- [x] Constrained output: a mask that holds generation to one complete JSON object
- [ ] **Gate still open:** the same logits from an independent engine, as a
      check that can be run again. Measured once by hand on the tiny fixture
      (2026-12-25, see the language-model path); nothing on a real model
- [x] Recognise user-defined tokens (type 4) in text without being asked, as the
      format's reference engine does; ids against that engine measured again
- [x] Stop `tc-generate` at every end-of-generation token: the ones the file
      names in a key and the three of the Llama 3 format by name; the set is
      printed before a run
- [x] Name the Unicode version of the tokenizer's classes: 15.0.0, the version
      the family's reference tokenizer had while the models were trained; the
      table, the fixture and the test each state it
- [x] Run that reference tokenizer (tiktoken 0.4.0) over every code point: its
      classes are this engine's table on all 1,112,064 scalar values, so the
      15.0.0 is a measurement for that release

## Licence and attribution

`roofline.c` is MIT — see [LICENSE](LICENSE).

The engine vendors nothing. `src/gguf.c` is an independent implementation
written against the GGUF specification; no ggml source is copied in.

Model weights are a separate matter, and [NOTICE.md](NOTICE.md) covers them.
Short version: **BioCLIP 2 is MIT**, so commercial use and redistribution of
quantized derivatives are fine as long as the notice travels with them — which
is why `tools/export_vit_gguf.py` writes `general.license`,
`general.license.link` and `general.source.revision` into every `.gguf` it
produces. A model file gets copied away from the repository that made it, so
the attribution has to live inside the file.

The licence is recorded in `tools/model-pins.json` alongside the SHA-256 pins,
so the one review that establishes *which bytes* a model is also establishes
*what you may do with them*.
