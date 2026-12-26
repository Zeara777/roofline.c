# tc — a transformer inference engine in C
# Stage 01: arena, GGUF loader, fp32 forward pass. Stage 02: NEON kernels, threads.

CC      ?= cc

# Sanitizer and STRICT builds get their own object trees. Sharing one meant
# `make ASAN=1 test` followed by `make tools` linked ASAN objects without the
# runtime and failed with a wall of undefined __asan_* symbols — a confusing
# error for a mundane cause.
BUILD   ?= build$(if $(X86),-x86$(filter-out -1,-$(X86)))$(if $(ASAN),-asan)$(if $(TSAN),-tsan)$(if $(STRICT),-strict)

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CSTD    := -std=c11
WARN    := -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes \
           -Wmissing-prototypes -Wpointer-arith -Wcast-align -Wwrite-strings
OPT     ?= -O2 -g -fno-omit-frame-pointer

# Arch flags. The M1 is the primary target; the x86 box is the second ISA for
# stage 02's cross-ISA kernel comparison.
ifeq ($(UNAME_M),arm64)
  ARCH := -mcpu=apple-m1
else ifeq ($(UNAME_M),aarch64)
  ARCH := -march=armv8.2-a+dotprod+fp16
else
  ARCH := -march=native
endif

# make X86=1     -> baseline x86-64: no AVX2, so every kernel is the scalar
#                   fallback. make X86=avx2 -> AVX2 + FMA + F16C, the kernels of
#                   src/*_avx2.h, whatever this CPU is. Both work on either
#                   machine: on the M1 the binaries run under Rosetta 2, which is
#                   a CORRECTNESS gate on a second ISA and never a measurement.
ifdef X86
  ifeq ($(X86),1)
    ARCH := -march=x86-64
  else ifeq ($(X86),avx2)
    ARCH := -march=x86-64 -mavx2 -mfma -mf16c
  else
    $(error X86 is 1 (baseline, the scalar fallback) or avx2, not '$(X86)')
  endif
  ifeq ($(UNAME_S),Darwin)
    ARCH += -arch x86_64
  endif
endif

CFLAGS  := $(CSTD) $(WARN) $(OPT) $(ARCH) -Isrc -MMD -MP
LDFLAGS := $(if $(X86),$(filter-out -m%,$(ARCH)))
LDLIBS  := -lm

# make STRICT=1  -> the full conversion-warning firehose. Worth running before commits.
ifdef STRICT
  CFLAGS += -Wconversion -Wsign-conversion -Wdouble-promotion
endif

# make ASAN=1  -> address + UB sanitizers. Slow; use for tests, not benchmarks.
ifdef ASAN
  CFLAGS  += -fsanitize=address,undefined -fno-sanitize-recover=all -O1
  LDFLAGS += -fsanitize=address,undefined
endif

# make TSAN=1  -> ThreadSanitizer. The gate for src/pool.c and every kernel
# that runs on it: a data race that a passing run merely got lucky on is
# reported here. Exclusive with ASAN (the runtimes do not coexist). Tests only.
ifdef TSAN
  ifdef ASAN
    $(error ASAN and TSAN cannot be combined)
  endif
  CFLAGS  += -fsanitize=thread -O1
  LDFLAGS += -fsanitize=thread
endif

LIB_SRC  := src/arena.c src/gguf.c src/ops.c src/pool.c src/gemm.c src/mha.c \
            src/dequant.c src/quant.c src/vit.c src/image.c src/ppm.c
LIB_SRC  += src/tokenizer.c src/lm_ops.c src/lm.c src/sampler.c src/json_mask.c
LIB_OBJ  := $(LIB_SRC:%.c=$(BUILD)/%.o)

TOOL_SRC := tools/tc_inspect.c tools/tc_bandwidth.c tools/tc_encode.c tools/tc_flops.c
TOOLS    := $(BUILD)/tc-inspect $(BUILD)/tc-bandwidth $(BUILD)/tc-encode \
            $(BUILD)/tc-flops
TOOL_SRC += tools/tc_generate.c
TOOLS    += $(BUILD)/tc-generate

# pthreads live in libc on both targets (libSystem; glibc >= 2.34), so this is a
# flag rather than a dependency. Darwin's clang warns that -pthread is unused.
# The library itself threads now (src/pool.c), so the flag is global rather
# than per-tool.
# glibc hides MAP_ANON, mkstemp and clock_gettime under -std=c11 unless a
# feature macro asks for them, and not every file that uses one asks.
ifneq ($(UNAME_S),Darwin)
  CFLAGS  += -pthread -D_DEFAULT_SOURCE
  LDFLAGS += -pthread
endif

TEST_SRC := tests/test_arena.c tests/test_gguf.c tests/test_ops.c tests/test_pool.c \
            tests/test_gemm.c tests/test_mha.c tests/test_vit.c tests/test_image.c \
            tests/test_ppm.c tests/test_quant.c
TEST_SRC += tests/test_tokenizer.c tests/test_lm.c tests/test_sampler.c \
            tests/test_json_mask.c tests/test_generate.c
TESTS    := $(TEST_SRC:tests/%.c=$(BUILD)/%)

.PHONY: all tools test bandwidth flops clean disk summary scan scan-history audit audit-status guards tables-check
.SECONDARY:
all: tools test

tools: $(TOOLS)

$(BUILD)/tc-inspect: $(BUILD)/tools/tc_inspect.o $(LIB_OBJ)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/tc-encode: $(BUILD)/tools/tc_encode.o $(LIB_OBJ)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/tc-generate: $(BUILD)/tools/tc_generate.o $(LIB_OBJ)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

# The compute roof. Links the library too, so the kernels can be measured
# against the peak they are being compared to.
$(BUILD)/tc-flops: $(BUILD)/tools/tc_flops.o $(LIB_OBJ)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

# Standalone: it measures the machine, not the engine, so it links no library.
$(BUILD)/tc-bandwidth: $(BUILD)/tools/tc_bandwidth.o
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

# The bandwidth every tc-inspect ceiling divides by. Refuses a sanitizer build:
# under a sanitizer it would measure the sanitizer. So does a translated build
# on the M1: it would measure Rosetta.
NOT_A_MEASUREMENT := $(if $(ASAN)$(TSAN),a sanitizer,$(if $(X86),$(if $(filter Darwin,$(UNAME_S)),Rosetta)))
bandwidth: $(BUILD)/tc-bandwidth
	@$(if $(NOT_A_MEASUREMENT),echo "refusing: this build would measure $(NOT_A_MEASUREMENT)" >&2; exit 1,./$<)

# The other roof. Same refusal.
flops: $(BUILD)/tc-flops
	@$(if $(NOT_A_MEASUREMENT),echo "refusing: this build would measure $(NOT_A_MEASUREMENT)" >&2; exit 1,./$<)

$(BUILD)/test_%: $(BUILD)/tests/test_%.o $(LIB_OBJ)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

# test_generate runs the tool itself, so `make test` alone has to build it. An
# order-only prerequisite: the tool is not linked into the test.
$(BUILD)/test_generate: | $(BUILD)/tc-generate

$(BUILD)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

# Disk is checked before tests because a test run can write fixtures and
# exports, and a truncated GGUF is worse than a failed write.
disk:
	@scripts/check-disk.sh

test: disk $(TESTS)
	@fail=0; for t in $(TESTS); do \
	  printf '\033[2m>>\033[0m %s\n' "$$t"; \
	  ./$$t || fail=1; \
	done; \
	if [ $$fail -eq 0 ]; then printf '\033[32mall tests passed\033[0m\n'; \
	else printf '\033[31mTESTS FAILED\033[0m\n'; exit 1; fi

# src/unicode_tables.h against its definition, Unicode 15.0.0 as the generator
# makes it from the `regex` package, on every code point. Needs the export
# .venv. `make test` needs no Python: it holds the table to the classes that
# tests/fixtures/tokenizer.gguf carries.
PY ?= .venv/bin/python
tables-check:
	@$(PY) tools/gen_unicode_tables.py --check

# --- security guards ---------------------------------------------------------
# The commit-time gate is git's pre-commit hook, not a make target: it has to
# fire for commits made outside this Makefile too. These targets are the manual
# half — the scan you run deliberately, and the audit that needs the network.

# Secret scan of the tracked tree. The staged equivalent runs on every commit.
scan:
	@scripts/secret-scan.sh tree

# Whole history. Slow, and worth doing once per repo rather than per session.
scan-history:
	@scripts/secret-scan.sh history

# Dependency advisories across every repo in scripts/guarded-repos.local.txt.
# Needs the network. Records the result so the SessionStart hook can stay quiet.
audit:
	@scripts/dep-audit.sh run

audit-status:
	@scripts/dep-audit.sh status

# Install the pre-commit secret hook into every guarded repo. Idempotent, and
# it refuses to overwrite a pre-commit hook it did not write.
guards:
	@scripts/install-guards.sh

# Scaffold today's session summary. Summaries live OUTSIDE the repo on purpose
# (see the global CLAUDE.md) so one can never end up in a commit or a PR.
summary:
	@scripts/session-summary.sh new $(or $(SLUG),$(error usage: make summary SLUG=<short-slug>))

clean:
	rm -rf $(BUILD)

-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)
