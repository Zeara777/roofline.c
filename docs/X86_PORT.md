# The x86 port

State on 2026-12-25. The project's second machine is a Linux x86-64 box that has
**never built this code**. Everything below was done on the M1, where x86-64
binaries run under Rosetta 2. That makes it a correctness result on a second
instruction set and nothing else: **no x86 performance number exists**, and
`make bandwidth` and `make flops` refuse to print one from a translated build.

## What ran, and what never did

| | Built | Executed | Where |
|---|---|---|---|
| Scalar fallbacks (`make X86=1`, baseline x86-64) | yes | **yes**, every test | Rosetta 2 |
| AVX2 + FMA + F16C kernels (`make X86=avx2`) | yes | **yes**, every test, ASAN+UBSan and TSAN | Rosetta 2 |
| The same sources against Linux headers | syntax and warnings only | no | Android NDK clang 18, bionic x86-64 |
| glibc, GCC, `-march=native` | **no** | **no** | needs the box |
| Any VNNI or AVX-512 kernel | **not written** | **no** | needs the box |

What Rosetta executes was probed with literal instructions (inline asm, results
checked in the highest lane) rather than read from CPUID, which under
translation advertises none of it. MEASURED on macOS 27, M1: AVX, AVX2, FMA and
F16C run and give the right values; VEX `vpdpbusd` (AVX-VNNI), AVX-512F and
AVX-512 VNNI fault. The first probe used intrinsics and reported AVX-512F as
working: the compiler had narrowed the operation to a scalar one.

## The AVX2 kernels

`src/gemm_avx2.h` and `src/mha_avx2.h` hold the primitives; panels, strips,
chunks, scratch contracts and refusals are the same code as on NEON. They are
selected at compile time by `__AVX2__ && __FMA__ && __F16C__` (`mha`: the first
two).

- **GEMM tile, 3x4.** NEON's 4x4 needs 16 accumulators, which is every ymm
  register. Twelve accumulators, three rows of A and one register for the row of
  B in flight are exactly sixteen.
- **Attention scores, 4 queries x 3 keys**, for the same reason. The value
  accumulation keeps 4 rows, 16 floats at a time.
- **Q8_0, Q4_K, Q6_K** decode in registers in `dot_k`'s order, so
  `tc_linear_q` is bit-identical to `tc_linear` on the dequantized matrix here
  too.

Each is gated against the scalar reference by the same tests and the same
tolerances as NEON, and `memcmp`'d across pool sizes. MEASURED under Rosetta:
`tc_linear_q` 4.0e-7 / 4.9e-7 / 4.4e-7 of sum|x·w| for Q8_0 / Q4_K / Q6_K
(tolerance 6e-6); `tc_mha` 8.9e-8 absolute (tolerance 8e-7); `tc_gemm` 5.3e-5
absolute at K = 1024 (tolerance 7e-4). Results are **not** bit-identical between
NEON and AVX2: eight lanes reduce in a different order from four.

The register counts are arithmetic. Whether 3x4 beats 2x6 or a packed 6x16
broadcast kernel on the real CPU is unknown until it is timed.

## VNNI: a design, not a kernel

A kernel that has never executed cannot be gated, so none is in the build.

**It is a different op.** `tc_linear_q` multiplies fp32 activations. VNNI
multiplies integers, so the activations must first be quantized to int8 per
block. That needs its own scalar reference and its own accuracy gate before any
SIMD; it is the same open item as the integer path on NEON (`sdot`).

**The instruction.** `vpdpbusd` multiplies four **unsigned** bytes by four
**signed** bytes and adds all four products to an int32 lane. It has two
encodings with different macros and intrinsics: VEX (`__AVXVNNI__`,
`_mm256_dpbusd_avx_epi32`) and EVEX (`__AVX512VNNI__` with `__AVX512VL__`,
`_mm256_dpbusd_epi32`). A CPU may have either one, both or neither.

**The saturation trap** is in what one writes when VNNI is missing. AVX2's
`vpmaddubsw` adds two u8 x s8 products into a **saturating int16**, silently
wrong past ±32767. `vpdpbusd` has no such intermediate (and `vpdpbusds`
saturates only the int32 sum), so a fallback can disagree with the VNNI kernel
on exactly the largest inputs. With x the int8 activation:

| Weights | u8 operand | s8 operand | Worst pair in int16 | `vpmaddubsw` |
|---|---|---|---|---|
| Q4_K, q in 0..15 | q | x | 2·15·128 = 3,840 | safe |
| Q6_K, stored q+32 in 0..63 | q+32 | x | 2·63·128 = 16,128 | safe |
| Q8_0, sign trick | \|q\| up to 128 | x·sign(q) | 2·128·127 = 32,512 | safe **only if x ≥ −127** |
| Q8_0, offset trick | x+128 up to 255 | q | 2·255·128 = 65,280 | **saturates** |

- **Q4_K**: q is unsigned already. Per sub-block, `sc · sum(q·x)`, minus
  `m · sum(x)`.
- **Q6_K**: feed the stored code and subtract `32 · sum(x)` per 16-weight
  sub-block. Both K-quants therefore want the activation block to carry its
  sums over 16 (ggml's Q8_K does). The int32 cannot overflow:
  16 sub-blocks x 16 x 63 x 128 x 128 is 2.6e8.
- **Q8_0**: neither operand is unsigned. The sign trick (`vpabsb` on the weight,
  `vpsignb` on x) is right for q = −128, whose absolute value reads as 128 in a
  u8, but negating x = −128 wraps back to −128. So the activation quantizer must
  clamp to ±127, and a test must feed it the extreme. The offset trick needs
  `128 · sum(q)` per block and is safe only with VNNI.

Gates it would owe: the scalar integer reference, exact equality of every int32
sum with it (integers have no tolerance), the extremes above, then the accuracy
cost of quantizing activations against fp32, measured on a real model.

## Linux risks found by reading

Not executed. The NDK compile covers the first two only as far as bionic goes.

1. **Feature macros.** `-std=c11` makes glibc hide `MAP_ANON`, `mkstemp` and
   `clock_gettime`. `src/arena.c`, `tests/test_gguf.c`, `tests/test_vit.c` and
   `tools/tc_encode.c` use them and define no macro, so the build would have
   failed. The Makefile now passes `-D_DEFAULT_SOURCE` off Darwin. DERIVED from
   how glibc's `features.h` works; bionic hides nothing and cannot confirm it.
2. **macOS-only calls** (`pthread_attr_set_qos_class_np`, `sysctlbyname`,
   `pthread_cpu_number_np`) are in `tc_bandwidth.c` and `tc_flops.c` only, all
   behind `__APPLE__`. On Linux threads are not steered to P or E cores and
   strays are not detected.
3. **`mlock`** is capped by `RLIMIT_MEMLOCK`; `tc-bandwidth` then prints
   "pages NOT locked" and goes on. Raise the limit first.
4. **SMT.** The default pool is every *logical* CPU. Two hyperthreads share the
   FMA ports, so try `tc-encode --threads=<physical cores>` too.
5. **`tc-flops` divides by the M1's 62 GB/s** unless given `--bw=`. Its expf
   time is the M1's as well.
6. **GCC and `-std=c11`** turn floating-point contraction off, where clang fuses
   within an expression. Reference and scalar tails then round differently from
   the M1's. The tolerances should hold (baseline x86-64 has no fused multiply
   and passes); not run.
7. **TSAN** can stop with "unexpected memory mapping" on kernels with
   `vm.mmap_rnd_bits` above 28. That is the kernel's setting, not a race.
8. **`-march=native` with AVX-512** still takes the 256-bit kernels; the
   compiler may use wider vectors in the scalar code around them.
9. `make scan` needs `gitleaks`; `test_vit` needs the two f32 GGUFs, which are
   not in the repository, and says SKIP without them.

## On the box

```sh
grep -m1 'model name' /proc/cpuinfo
grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|fma|f16c|avx_vnni|avx512f|avx512vl|avx512_vnni)$'
nproc; cc --version; ldd --version | head -1

# correctness: native, then both forced variants
make && make X86=1 && make X86=avx2
make STRICT=1 all                          # must be silent
make ASAN=1
make TSAN=1 test                           # see risk 7
make X86=1 ASAN=1                          # the fallbacks, sanitized
TC_REAL_GGUF=/path/to/a-Q4_K_M.gguf ./build/test_quant    # opt-in

# then the two roofs, on a quiet machine, three times each
ulimit -l unlimited                        # may need root; see risk 3
make bandwidth
./build/tc-flops --bw=<best read GB/s from the line above>
```

`tc-flops` should name AVX2, 8-wide, in its second line. If it says SCALAR, the
CPU or the flags have no AVX2 + FMA and the kernels are the fallbacks.
