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
    (BPE tokenizer, RMSNorm/RoPE/GQA/SwiGLU) is deferred
02  quantization + hand-written SIMD (NEON on M1, AVX2/VNNI on x86)
                                                    ← opened: NEON fp32 GEMM at
    80% of the single-thread roof; quantized kernels and threads next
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

C11, no dependencies beyond libc. Clean under `-Wall -Wextra -Wpedantic`, under
`STRICT=1`, and under ASAN+UBSan.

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
    1 thread               102.0 GFLOP/s      <- 99.6% of the 102.4 spec product
    8 threads              456.8 GFLOP/s
  the ridge point
    456.8 GFLOP/s / 62.0 GB/s = 7.4 flops per byte
  tc_ref_gemm — the reference, the definition of the op
    [257,1024] x [4096,1024]^T      2.40 GFLOP/s   0.52% of peak
    arithmetic intensity 128.5 flops/byte
  tc_gemm — stage 02, NEON 4x4 tile, one thread
    [257,1024] x [4096,1024]^T     82.01 GFLOP/s   80.4% of 1-thread peak, 34.2x the reference
  tc_ref_mha — the reference, the definition of the op
    T=257, 16 heads of 64            8.58 GFLOP/s   8.45% of 1-thread peak
    0.757 s for 24 layers — the forward's second line, after the matmuls
  tc_mha — stage 02, 4-row strip, one thread
    T=257, 16 heads of 64           46.75 GFLOP/s   46.0% of 1-thread peak, 5.5x the reference
    0.139 s for 24 layers, of which 0.067 s is expf that neither kernel approximates
```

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
0.067 s is `expf`, now half the kernel and the floor under it. What is left of
the gap is threads (the chip peak is another 4.5x), the quantized kernels, and
a GELU and a layernorm that the same profile says are worth 4% together.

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
`tests/fixtures/ops.gguf`, with a tolerance per op.

**`gemm.c`** — stage 02 opens: the fp32 GEMM, NEON 4x4 register tile, sixteen
independent accumulators so the FMA pipes run at throughput rather than
latency, and a B-panel-outer loop order that streams the 16 MiB weight matrix
from memory once instead of 65 times. Gated against `tc_ref_gemm` in
`test_gemm` (41 checks: every tile/tail path, golden vectors, bit-stable
reruns), tolerances ~10x the measured reassociation error. The reduction order
of each output element is a fixed function of (M, N, K), so threading — when
it lands — partitions elements, never K, and the bits cannot depend on thread
count. The ViT forward's matmuls now run through it: `test_vit` went from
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
(2793 checks: every strip and tail path, each of `head_dim`'s three walks,
multi-head strides, golden vectors, bit-stable reruns, a scratch canary, and
scores driven past fp32's exp range so a dropped max-subtraction fails outright
rather than drifting). Its tolerance is **8e-7 absolute against a measured
7.45e-8**, far tighter than the GEMM's, and that is a design property rather
than luck: the softmax is computed in the reference's own order and precision,
and the value accumulation sweeps keys ascending as the reference does, so the
only reassociation in the kernel is in the score dot products. It needs more
scratch than the reference — a strip, not a row — so it exposes
`tc_mha_scratch_floats()` and the caller sizes its arena from that rather than
assuming.

**`dequant.c`** — the seam between whatever type a file stores and the fp32 the
kernels take. F32 is a pointer into the mapping and costs nothing; F16 is
converted once into the arena. Quantized types land here next, with the same
signature.

**`vit.c`** — the CLIP vision transformer forward pass, end to end: patch embed,
24 pre-LN blocks, CLS pooling, projection. On BioCLIP-2 (ViT-L/14) the
embedding's cosine against PyTorch is **0.999999919** in fp32, gated at five
taps. The architecture — activation, pooling, LayerScale, eps, tensor order —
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
activations. `--config-only` needs no torch and answers the architecture
question straight from the hub:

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
$ ./build/tc-encode bioclip2-vit-l14-f32.gguf tests/fixtures/photo.ppm \
      --compare bioclip2-vit-l14-f16.gguf
  320x240 RGB -> resize 298x224 -> crop 224        (1.4 ms)
  embedding[768]  norm 46.252588                   (4.48 s, tc_gemm + tc_mha, 1 thread)

  the cost of that file's precision, on this image
    cosine      0.999999755
    max |delta| 4.204e-03
    norm ratio  0.999946
```

That 4.48 s is mostly **not compute**: it includes faulting the 1.1 GiB mapping
in from disk, and on an 8 GiB machine it varies run to run (4.5–6.7 s observed)
because the pages do not all stay resident. The compute is the stable number —
**2.19–2.21 s** (`/usr/bin/time -p ./build/test_vit`, user), from 2.88 s before
`tc_mha` and 67.5 s before either stage-02 kernel.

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

## Next

- [x] Scalar fp32 reference kernels: matmul, softmax, layernorm, gelu
- [x] Golden-vector harness reading `*-fixtures.gguf`
- [x] ViT forward: patch embed → pos → 24 blocks → CLS pool → projection
- [x] **Gate:** embedding cosine ≥ 0.9999 vs the PyTorch reference — 0.999999919
- [x] Measure the bandwidth instead of quoting the spec — 62 GB/s read
- [x] Measure the *other* roof too — 102.0 GFLOP/s on one thread, 456.8 on
      eight; `tc_ref_gemm` sits at 0.52% of it
- [x] Spend the first of that budget: NEON 4x4-tile GEMM, gated against the
      reference — 82–84 GFLOP/s, 80–84% of the one-thread peak, encode
      67.5 s → 2.8 s with the cosine against PyTorch unmoved
- [x] Profile before guessing what is next — `sample` over a warm forward put
      attention at 27% of it and nothing else above 3%
- [x] Spend the second: a 4-row-strip NEON attention kernel, gated against the
      reference at 8e-7 — 46–47% of the one-thread peak, 5.5x the reference,
      forward 2.88 s → 2.21 s, cosine against PyTorch again unmoved
- [x] Preprocessing: PIL's bicubic in 22-bit fixed point, centre crop, CLIP
      mean/std — gated at **byte equality** against PIL, 70 checks
- [x] A decoder, so a real photograph can get in: P6/P5 (PPM/PGM), and
      `tc-encode` — decode → preprocess → encode, from a file on disk
- [ ] Prototype classifier + roster filter
- [ ] **Result:** top-1/top-3 as a function of encoder weight precision
- [ ] *Deferred by design:* a tensor descriptor and op dispatch — the reference
      kernels take raw pointers so the indexing stays checkable; the descriptor
      arrives when a graph needs it (see `src/ops.h`)
- [ ] *Deferred:* BPE tokenizer and the causal-LM path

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
