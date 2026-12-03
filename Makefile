# Quran ASR — optimized headless C engine, shared/static libraries, and CLI
#
# Build:   make
# Test:    make test          (unit + fbank golden, needs no model or ORT)
# Gate:    make golden        (token-identical transcript, needs model + ORT)
# Bench:   make bench         (fbank + CLI latency benchmark)
# Install: make install PREFIX=/usr/local

PROJECT_ROOT := $(patsubst %/,%,$(dir $(realpath $(lastword $(MAKEFILE_LIST)))))
SRC_DIR      := $(PROJECT_ROOT)/src
TEST_DIR     := $(PROJECT_ROOT)/tests
VENV         ?= $(HOME)/quran-asr/.venv
PYTHON       ?= $(if $(wildcard $(VENV)/bin/python3),$(VENV)/bin/python3,python3)

# ONNX Runtime: headers + shared library. Override ORT_ROOT / ORT_INC / ORT_LIB.
ORT_ROOT     ?= $(PROJECT_ROOT)/onnxruntime-dist
ORT_INC      ?= $(if $(wildcard $(ORT_ROOT)/include),$(ORT_ROOT)/include,$(PROJECT_ROOT)/onnxruntime/include)
ORT_DIST_LIB := $(wildcard $(ORT_ROOT)/lib/libonnxruntime.so* $(ORT_ROOT)/lib/libonnxruntime.dylib $(ORT_ROOT)/lib/onnxruntime.dll)
ORT_VENV_LIB := $(wildcard $(VENV)/lib/python*/site-packages/onnxruntime/capi)
ORT_LIB      ?= $(if $(ORT_DIST_LIB),$(ORT_ROOT)/lib,$(firstword $(ORT_VENV_LIB) /usr/local/lib /opt/homebrew/lib))

MA_INC       := $(PROJECT_ROOT)/miniaudio-master
ARCH         := $(shell uname -m 2>/dev/null || echo unknown)
OS           := $(shell uname -s 2>/dev/null || echo Windows)

CC           ?= cc
AR           ?= ar
CFLAGS       ?= -O3
CFLAGS       += -std=c99 -fPIC -Wall -Wextra -Wshadow -Wstrict-prototypes \
                -Wno-unused-parameter -fno-math-errno -fno-trapping-math \
                -MMD -MP -I$(SRC_DIR) \
                -isystem $(ORT_INC) -isystem $(ORT_INC)/onnxruntime/core/session \
                -isystem $(MA_INC)
ASFLAGS      += -fPIC

# Opt-in host tuning: `make NATIVE=1` (adds -march=native, not portable binaries).
ifeq ($(NATIVE),1)
CFLAGS       += -march=native
endif
# Opt-in link-time optimization: `make LTO=1`.
ifeq ($(LTO),1)
CFLAGS       += -flto=auto -ffat-lto-objects
endif

# Platform-specific shared library, linker and thread flags.
ifeq ($(OS),Darwin)
SHARED_EXT   := dylib
SHARED_FLAGS := -dynamiclib -Wl,-install_name,@rpath/libquran_asr.$(SHARED_EXT)
RPATH_LIB    := -Wl,-rpath,@loader_path -Wl,-rpath,$(ORT_LIB)
RPATH_CLI    := -Wl,-rpath,@loader_path -Wl,-rpath,$(ORT_LIB)
SYS_LIBS     := -lm
else ifeq ($(OS),Windows_NT)
SHARED_EXT   := dll
SHARED_FLAGS := -shared
RPATH_LIB    :=
RPATH_CLI    :=
SYS_LIBS     := -lm -lpthread
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(OS)))
SHARED_EXT   := dll
SHARED_FLAGS := -shared
RPATH_LIB    :=
RPATH_CLI    :=
SYS_LIBS     := -lm -lpthread
else
SHARED_EXT   := so
SHARED_FLAGS := -shared
RPATH_LIB    := -Wl,-rpath,$(ORT_LIB)
RPATH_CLI    := -Wl,-rpath,$(PROJECT_ROOT) -Wl,-rpath,$(ORT_LIB)
SYS_LIBS     := -lm -lpthread -ldl
endif

LDFLAGS_LIB  := -L$(ORT_LIB) -lonnxruntime $(SYS_LIBS) $(RPATH_LIB)
LDFLAGS_CLI  := -L$(PROJECT_ROOT) -lquran_asr -L$(ORT_LIB) -lonnxruntime \
                $(SYS_LIBS) $(RPATH_CLI)

LIB_C_SRCS   := $(SRC_DIR)/quran_asr.c $(SRC_DIR)/ctc.c $(SRC_DIR)/fbank.c \
                $(SRC_DIR)/wav_io.c $(SRC_DIR)/quran_tracker.c $(SRC_DIR)/quran_tutor.c
LIB_ASM_SRCS :=
ifeq ($(ARCH),x86_64)
CFLAGS       += -DQASR_HAS_AVX2_ASM=1
LIB_ASM_SRCS += $(SRC_DIR)/fbank_avx2.S
endif

LIB_OBJS     := $(LIB_C_SRCS:.c=.o) $(LIB_ASM_SRCS:.S=.o)
CLI_SRCS     := $(SRC_DIR)/main.c
CLI_OBJS     := $(CLI_SRCS:.c=.o)
ALL_DEPS     := $(LIB_C_SRCS:.c=.d) $(CLI_SRCS:.c=.d) \
                $(TEST_DIR)/test_fbank.d $(TEST_DIR)/test_unit.d \
                $(TEST_DIR)/test_tracker.d $(TEST_DIR)/test_tutor.d

STATIC_LIB   := $(PROJECT_ROOT)/libquran_asr.a
SHARED_LIB   := $(PROJECT_ROOT)/libquran_asr.$(SHARED_EXT)
TARGET       := $(PROJECT_ROOT)/quran_asr

FBANK_OBJS   := $(SRC_DIR)/fbank.o $(LIB_ASM_SRCS:.S=.o)
UNIT_OBJS    := $(SRC_DIR)/ctc.o $(SRC_DIR)/fbank.o $(LIB_ASM_SRCS:.S=.o)
TRACKER_OBJS := $(SRC_DIR)/quran_tracker.o
TUTOR_OBJS   := $(SRC_DIR)/quran_tutor.o $(SRC_DIR)/quran_tracker.o

.PHONY: all clean test golden bench index bench-tracker bench-tutor wasm web install

all: $(STATIC_LIB) $(SHARED_LIB) $(TARGET)

$(STATIC_LIB): $(LIB_OBJS)
	$(AR) rcs $@ $^

$(SHARED_LIB): $(LIB_OBJS)
	$(CC) $(SHARED_FLAGS) -o $@ $^ $(LDFLAGS_LIB)

$(TARGET): $(CLI_OBJS) $(SHARED_LIB)
	$(CC) -o $@ $(CLI_OBJS) $(LDFLAGS_CLI)

$(SRC_DIR)/%.o: $(SRC_DIR)/%.c
	$(CC) $(CFLAGS) -c -o $@ $<

$(SRC_DIR)/%.o: $(SRC_DIR)/%.S
	$(CC) $(ASFLAGS) -c -o $@ $<

# --- tests (no ONNX Runtime or model required) -------------------------
$(TEST_DIR)/test_fbank: $(TEST_DIR)/test_fbank.c $(FBANK_OBJS)
	$(CC) $(CFLAGS) -o $@ $(TEST_DIR)/test_fbank.c $(FBANK_OBJS) -lm

$(TEST_DIR)/test_unit: $(TEST_DIR)/test_unit.c $(UNIT_OBJS)
	$(CC) $(CFLAGS) -o $@ $(TEST_DIR)/test_unit.c $(UNIT_OBJS) -lm

$(TEST_DIR)/test_tracker: $(TEST_DIR)/test_tracker.c $(TRACKER_OBJS)
	$(CC) $(CFLAGS) -o $@ $(TEST_DIR)/test_tracker.c $(TRACKER_OBJS) -lm

$(TEST_DIR)/test_tutor: $(TEST_DIR)/test_tutor.c $(TUTOR_OBJS)
	$(CC) $(CFLAGS) -o $@ $(TEST_DIR)/test_tutor.c $(TUTOR_OBJS) -lm

test: $(TEST_DIR)/test_unit $(TEST_DIR)/test_fbank $(TEST_DIR)/test_tracker $(TEST_DIR)/test_tutor
	cd $(TEST_DIR) && ./test_unit
	cd $(TEST_DIR) && ./test_tracker $(if $(wildcard $(PROJECT_ROOT)/data/quran_index.bin),../data/quran_index.bin,)
	cd $(TEST_DIR) && ./test_tutor $(if $(wildcard $(PROJECT_ROOT)/data/quran_index.bin),../data/quran_index.bin,)
	cd $(TEST_DIR) && ./test_fbank data/test_audio.raw
	cd $(TEST_DIR) && $(PYTHON) ../tools/compare_fbank.py \
		--c fbank_c.txt --ref golden/fbank_py.txt --tol 1e-2

# Token gate: byte-identical transcript on the 8 s Al-Fātiḥah clip.
golden: $(TARGET)
	cd $(PROJECT_ROOT) && ./scripts/golden_test.sh

index:
	cd $(PROJECT_ROOT) && $(PYTHON) tools/build_quran_index.py

bench-tracker: $(TARGET)
	cd $(PROJECT_ROOT) && $(PYTHON) tools/bench_tracker.py

bench-tutor: $(TARGET)
	cd $(PROJECT_ROOT) && $(PYTHON) tools/bench_tutor.py

# WASM core: wasi-libc via clang, or zig's bundled wasi target as fallback.
WASI_CC      ?= $(shell command -v clang 2>/dev/null)
WASI_SYSROOT ?= /usr/share/wasi-sysroot
WASM_C_SRCS  := $(PROJECT_ROOT)/wasm/qasr_wasm.c $(SRC_DIR)/fbank.c $(SRC_DIR)/ctc.c \
                $(SRC_DIR)/quran_tracker.c $(SRC_DIR)/quran_tutor.c
WASM_FLAGS   := -mexec-model=reactor -O3 -std=c99 -fno-math-errno -fno-trapping-math \
                -I$(SRC_DIR) -Wl,--no-entry -Wl,--export-dynamic

wasm:
	@mkdir -p $(PROJECT_ROOT)/web/wasm
	@if [ -n "$(WASI_CC)" ] && [ -d "$(WASI_SYSROOT)" ]; then \
		echo "wasm: clang --target=wasm32-wasip1 (sysroot $(WASI_SYSROOT))"; \
		$(WASI_CC) --target=wasm32-wasip1 --sysroot=$(WASI_SYSROOT) $(WASM_FLAGS) \
			-o $(PROJECT_ROOT)/web/wasm/qasr_core.wasm $(WASM_C_SRCS); \
	elif command -v zig >/dev/null 2>&1; then \
		echo "wasm: zig cc -target wasm32-wasi"; \
		zig cc -target wasm32-wasi $(WASM_FLAGS) \
			-o $(PROJECT_ROOT)/web/wasm/qasr_core.wasm $(WASM_C_SRCS); \
	else \
		echo "wasm: need clang + wasi-sysroot (WASI_SYSROOT=...) or zig cc on PATH" >&2; \
		exit 1; \
	fi

web: wasm
	@mkdir -p $(PROJECT_ROOT)/web/assets $(PROJECT_ROOT)/web/vendor
	@if [ -f "$(PROJECT_ROOT)/onnxruntime-web/ort-wasm-simd-threaded.mjs" ]; then \
		cp -f $(PROJECT_ROOT)/onnxruntime-web/ort-wasm-simd-threaded.* $(PROJECT_ROOT)/web/vendor/; \
	fi
	@if [ -f "$(PROJECT_ROOT)/onnxruntime-web/ort.wasm.min.mjs" ]; then \
		cp -f $(PROJECT_ROOT)/onnxruntime-web/ort.wasm.min.mjs $(PROJECT_ROOT)/web/vendor/; \
	fi
	@if [ -f "$(PROJECT_ROOT)/models/tokens.txt" ]; then \
		cp -f $(PROJECT_ROOT)/models/tokens.txt $(PROJECT_ROOT)/web/assets/; \
	fi
	@if [ -f "$(PROJECT_ROOT)/data/quran_index.bin" ]; then \
		cp -f $(PROJECT_ROOT)/data/quran_index.bin $(PROJECT_ROOT)/web/assets/; \
	fi
	@if [ -f "$(PROJECT_ROOT)/models/zipformer_p_arabic_v3.1.int8.onnx" ]; then \
		cp -f $(PROJECT_ROOT)/models/zipformer_p_arabic_v3.1.int8.onnx $(PROJECT_ROOT)/web/assets/; \
	fi

bench: $(TEST_DIR)/test_fbank $(TARGET)
	cd $(TEST_DIR) && ./test_fbank data/test_audio.raw
	cd $(PROJECT_ROOT) && ./quran_asr --file tests/data/fatiha8s.raw --bench

clean:
	rm -f $(LIB_OBJS) $(CLI_OBJS) $(ALL_DEPS) \
		$(STATIC_LIB) $(SHARED_LIB) $(TARGET) \
		$(TEST_DIR)/test_fbank $(TEST_DIR)/test_unit $(TEST_DIR)/test_tracker $(TEST_DIR)/test_tutor \
		$(TEST_DIR)/fbank_c.txt $(PROJECT_ROOT)/web/wasm/qasr_core.wasm
	rm -rf $(PROJECT_ROOT)/build/cui_shaping

PREFIX ?= /usr/local
install: $(STATIC_LIB) $(SHARED_LIB) $(TARGET)
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/lib $(DESTDIR)$(PREFIX)/bin
	install -m 644 $(SRC_DIR)/quran_asr.h $(SRC_DIR)/fbank.h $(SRC_DIR)/wav_io.h \
		$(SRC_DIR)/quran_tracker.h $(SRC_DIR)/quran_tutor.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 $(STATIC_LIB) $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(SHARED_LIB) $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/
	@echo "Installed to $(DESTDIR)$(PREFIX)"

-include $(ALL_DEPS)
