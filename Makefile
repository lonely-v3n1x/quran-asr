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
ORT_DIST_LIB := $(wildcard $(ORT_ROOT)/lib/libonnxruntime.so*)
ORT_VENV_LIB := $(wildcard $(VENV)/lib/python*/site-packages/onnxruntime/capi)
ORT_LIB      ?= $(if $(ORT_DIST_LIB),$(ORT_ROOT)/lib,$(firstword $(ORT_VENV_LIB) /usr/local/lib))

MA_INC       := $(PROJECT_ROOT)/miniaudio-master
ARCH         := $(shell uname -m)

CC           := gcc
CFLAGS       := -std=c99 -O3 -fPIC -Wall -Wextra -Wshadow -Wstrict-prototypes \
                -Wno-unused-parameter -fno-math-errno -fno-trapping-math \
                -MMD -MP -I$(SRC_DIR) \
                -isystem $(ORT_INC) -isystem $(ORT_INC)/onnxruntime/core/session \
                -isystem $(MA_INC)
ASFLAGS      := -fPIC
LDFLAGS_LIB  := -L$(ORT_LIB) -lonnxruntime -lm -lpthread -Wl,-rpath,$(ORT_LIB)
LDFLAGS_CLI  := -L$(PROJECT_ROOT) -lquran_asr -L$(ORT_LIB) -lonnxruntime \
                -lm -lpthread -ldl -Wl,-rpath,$(PROJECT_ROOT) -Wl,-rpath,$(ORT_LIB)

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
SHARED_LIB   := $(PROJECT_ROOT)/libquran_asr.so
TARGET       := $(PROJECT_ROOT)/quran_asr

FBANK_OBJS   := $(SRC_DIR)/fbank.o $(LIB_ASM_SRCS:.S=.o)
UNIT_OBJS    := $(SRC_DIR)/ctc.o $(SRC_DIR)/fbank.o $(LIB_ASM_SRCS:.S=.o)
TRACKER_OBJS := $(SRC_DIR)/quran_tracker.o
TUTOR_OBJS   := $(SRC_DIR)/quran_tutor.o $(SRC_DIR)/quran_tracker.o

.PHONY: all clean test golden bench index bench-tracker bench-tutor wasm web install

all: $(STATIC_LIB) $(SHARED_LIB) $(TARGET)

$(STATIC_LIB): $(LIB_OBJS)
	ar rcs $@ $^

$(SHARED_LIB): $(LIB_OBJS)
	$(CC) -shared -o $@ $^ $(LDFLAGS_LIB)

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

wasm:
	@mkdir -p $(PROJECT_ROOT)/web/wasm
	clang --target=wasm32-wasip1 --sysroot=/usr/share/wasi-sysroot \
		-mexec-model=reactor -O3 -std=c99 -fno-math-errno -fno-trapping-math \
		-I$(SRC_DIR) -Wl,--no-entry -Wl,--export-dynamic \
		-o $(PROJECT_ROOT)/web/wasm/qasr_core.wasm \
		$(PROJECT_ROOT)/wasm/qasr_wasm.c $(SRC_DIR)/fbank.c $(SRC_DIR)/ctc.c \
		$(SRC_DIR)/quran_tracker.c $(SRC_DIR)/quran_tutor.c

web: wasm
	@mkdir -p $(PROJECT_ROOT)/web/assets $(PROJECT_ROOT)/web/vendor
	@if [ -f "$(PROJECT_ROOT)/onnxruntime-web/ort-wasm-simd-threaded.mjs" ]; then \
		cp -f $(PROJECT_ROOT)/onnxruntime-web/ort-wasm-simd-threaded.* $(PROJECT_ROOT)/web/vendor/; \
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
