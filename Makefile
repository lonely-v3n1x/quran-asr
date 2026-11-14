# Quran ASR — native C engine + CUI app
#
# Build:   make
# Test:    make test          (fbank golden, needs no model)
# Gate:    make golden        (token-identical transcript, needs model)
# Install: make install PREFIX=/usr/local
#
# Third-party trees (CUI, miniaudio, onnxruntime) and the .onnx model are not
# committed; run scripts/fetch_deps.sh and scripts/fetch_models.sh first.

PROJECT_ROOT := $(patsubst %/,%,$(dir $(realpath $(lastword $(MAKEFILE_LIST)))))
SRC_DIR      := $(PROJECT_ROOT)/src
TEST_DIR     := $(PROJECT_ROOT)/tests
VENV         ?= $(HOME)/quran-asr/.venv

# ONNX Runtime: headers + shared library. Override for your own install.
ORT_ROOT ?= $(PROJECT_ROOT)/onnxruntime-dist
ORT_INC  ?= $(if $(wildcard $(ORT_ROOT)/include),$(ORT_ROOT)/include,$(PROJECT_ROOT)/onnxruntime/include)
ORT_LIB  ?= $(if $(wildcard $(ORT_ROOT)/lib),$(ORT_ROOT)/lib,$(VENV)/lib/python3.14/site-packages/onnxruntime/capi)

CUI_SRC  := $(PROJECT_ROOT)/CUI
CUI_INC  := $(CUI_SRC)/include
CUI_BUILD := $(PROJECT_ROOT)/build/cui_shaping
MA_INC   := $(PROJECT_ROOT)/miniaudio-master

CC      := gcc
CFLAGS  := -std=c99 -O2 -Wall -Wextra -Wno-unused-parameter -Wno-unused-result \
           -I$(SRC_DIR) -I$(ORT_INC) -I$(ORT_INC)/onnxruntime/core/session \
           -I$(CUI_INC) -I$(MA_INC)
LDFLAGS := -L$(ORT_LIB) -L$(CUI_BUILD) -lonnxruntime -lcui -lm \
           -Wl,-rpath,$(ORT_LIB) -lX11 -lXext -lXcursor -lXi -lXrandr \
           -lXinerama -lXfixes -lpthread -ldl -lrt

TARGET := $(PROJECT_ROOT)/quran_asr
SRCS   := $(SRC_DIR)/main.c $(SRC_DIR)/quran_asr.c $(SRC_DIR)/fbank.c $(SRC_DIR)/wav_io.c
OBJS   := $(SRCS:.c=.o)

.PHONY: all clean test golden cui-shaped install

all: $(TARGET)

# CUI built with Arabic shaping enabled. The prebuilt static lib has shaping
# off, which draws Arabic as isolated, unjoined letterforms.
cui-shaped:
	@if [ ! -f "$(CUI_BUILD)/libcui.a" ]; then \
		echo "configuring CUI with CUI_TEXT_SHAPING=ON"; \
		cmake -S "$(CUI_SRC)" -B "$(CUI_BUILD)" -G Ninja \
			-DCUI_TEXT_SHAPING=ON -DCUI_BUILD_EXAMPLES=OFF \
			-DCUI_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null; \
		cmake --build "$(CUI_BUILD)" -j$$(nproc) >/dev/null; \
	fi

$(TARGET): cui-shaped $(OBJS)
	$(CC) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

# --- tests -------------------------------------------------------------
# Fbank golden: C vs the committed torchaudio reference. No model required.
$(TEST_DIR)/test_fbank: $(TEST_DIR)/test_fbank.c $(SRC_DIR)/fbank.c $(SRC_DIR)/fbank.h
	$(CC) -O2 -I$(SRC_DIR) -o $@ $(TEST_DIR)/test_fbank.c $(SRC_DIR)/fbank.c -lm

test: $(TEST_DIR)/test_fbank
	cd $(TEST_DIR) && ./test_fbank data/test_audio.raw
	cd $(TEST_DIR) && $(VENV)/bin/python3 ../tools/compare_fbank.py \
		--c fbank_c.txt --ref golden/fbank_py.txt --tol 1e-2

# Token gate: byte-identical transcript on the 8 s Al-Fātiḥah clip.
golden: $(TARGET)
	cd $(PROJECT_ROOT) && ./scripts/golden_test.sh

clean:
	rm -f $(OBJS) $(TARGET) $(TEST_DIR)/test_fbank $(TEST_DIR)/fbank_c.txt

# --- install -----------------------------------------------------------
PREFIX  ?= /usr/local
install: $(TARGET)
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/bin
	install -m 644 $(SRC_DIR)/quran_asr.h $(SRC_DIR)/fbank.h $(DESTDIR)$(PREFIX)/include/
	install -m 755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/
	@echo "Installed to $(DESTDIR)$(PREFIX)"