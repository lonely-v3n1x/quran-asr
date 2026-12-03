const decoder = new TextDecoder("utf-8");
const encoder = new TextEncoder();

function createWasiImports(getMem) {
  return {
    wasi_snapshot_preview1: {
      fd_write: (_fd, iovs, iovsLen, nwritten) => {
        const view = new DataView(getMem().buffer);
        let total = 0;
        for (let i = 0; i < iovsLen; i++) {
          total += view.getUint32(iovs + i * 8 + 4, true);
        }
        view.setUint32(nwritten, total, true);
        return 0;
      },
      fd_close: () => 0,
      fd_seek: () => 0,
      fd_read: () => 0,
      fd_fdstat_get: () => 8,
      fd_prestat_get: () => 8,
      fd_prestat_dir_name: () => 8,
      environ_sizes_get: (countPtr, bufSizePtr) => {
        const view = new DataView(getMem().buffer);
        view.setUint32(countPtr, 0, true);
        view.setUint32(bufSizePtr, 0, true);
        return 0;
      },
      environ_get: () => 0,
      proc_exit: (code) => {
        throw new Error(`WASI proc_exit(${code})`);
      },
      clock_time_get: (_id, _prec, outPtr) => {
        const view = new DataView(getMem().buffer);
        view.setBigUint64(outPtr, 0n, true);
        return 0;
      },
    },
  };
}

function readCString(mem, ptr) {
  if (!ptr) return "";
  const bytes = new Uint8Array(mem.buffer);
  let end = ptr;
  while (end < bytes.length && bytes[end] !== 0) end++;
  return decoder.decode(bytes.subarray(ptr, end));
}

export class QasrWasm {
  constructor(instance) {
    this.ex = instance.exports;
    this.mem = this.ex.memory;
    this.fbankOutPtr = this.ex.qasr_wasm_alloc(61 * 80 * 4);
    this.audioInPtr = 0;
    this.audioInCapBytes = 0;
  }

  static async load(wasmUrl = "./wasm/qasr_core.wasm") {
    let instance;
    const imports = createWasiImports(() => instance.exports.memory);
    try {
      const resp = await fetch(wasmUrl);
      if (!resp.ok) {
        throw new Error(`Failed to fetch ${wasmUrl}: HTTP ${resp.status}`);
      }
      if (WebAssembly.instantiateStreaming) {
        try {
          const result = await WebAssembly.instantiateStreaming(resp.clone(), imports);
          instance = result.instance;
        } catch {
          const bytes = await resp.arrayBuffer();
          const result = await WebAssembly.instantiate(bytes, imports);
          instance = result.instance;
        }
      } else {
        const bytes = await resp.arrayBuffer();
        const result = await WebAssembly.instantiate(bytes, imports);
        instance = result.instance;
      }
    } catch (err) {
      throw new Error(`WASM load error: ${err.message}`);
    }
    const bridge = new QasrWasm(instance);
    bridge.ex.qasr_wasm_fbank_init();
    return bridge;
  }

  _writeUtf8(str) {
    const bytes = encoder.encode(str);
    const ptr = this.ex.qasr_wasm_alloc(bytes.length + 1);
    const heap = new Uint8Array(this.mem.buffer);
    heap.set(bytes, ptr);
    heap[ptr + bytes.length] = 0;
    return ptr;
  }

  _ensureAudioPtr(byteLen) {
    if (byteLen > this.audioInCapBytes) {
      if (this.audioInPtr) {
        this.ex.qasr_wasm_free(this.audioInPtr);
      }
      const nextCap = Math.max(byteLen, this.audioInCapBytes * 2, 65536);
      this.audioInPtr = this.ex.qasr_wasm_alloc(nextCap);
      this.audioInCapBytes = nextCap;
    }
    return this.audioInPtr;
  }

  computeFbankFrames(samplesFloat32, firstFrame, frameCount = 61) {
    const neededBytes = frameCount * 80 * 4;
    if (frameCount !== 61) {
      throw new Error(`Unsupported frameCount ${frameCount}; expected 61`);
    }
    const inBytes = samplesFloat32.byteLength;
    const inPtr = this._ensureAudioPtr(inBytes);
    new Float32Array(this.mem.buffer, inPtr, samplesFloat32.length).set(samplesFloat32);

    this.ex.qasr_wasm_fbank_compute_frames(
      inPtr,
      samplesFloat32.length,
      firstFrame,
      frameCount,
      this.fbankOutPtr
    );

    const outCopy = new Float32Array(frameCount * 80);
    outCopy.set(new Float32Array(this.mem.buffer, this.fbankOutPtr, neededBytes / 4));
    return outCopy;
  }

  initCtc(tokensUtf8) {
    const ptr = this._writeUtf8(tokensUtf8);
    try {
      if (this.ex.qasr_wasm_ctc_init(ptr) !== 1) {
        throw new Error("qasr_wasm_ctc_init failed");
      }
    } finally {
      this.ex.qasr_wasm_free(ptr);
    }
  }

  resetCtc() {
    this.ex.qasr_wasm_ctc_reset();
  }

  ctcStep(logProbsFloat32, numFrames, vocabSize = 251) {
    const ptr = this.ex.qasr_wasm_alloc(logProbsFloat32.byteLength);
    try {
      new Float32Array(this.mem.buffer, ptr, logProbsFloat32.length).set(logProbsFloat32);
      const outPtr = this.ex.qasr_wasm_ctc_step(ptr, numFrames, vocabSize);
      return readCString(this.mem, outPtr);
    } finally {
      this.ex.qasr_wasm_free(ptr);
    }
  }

  ctcTranscript() {
    return readCString(this.mem, this.ex.qasr_wasm_ctc_transcript());
  }

  ctcLastConf() {
    return this.ex.qasr_wasm_ctc_last_conf();
  }

  loadTrackerIndex(indexUint8) {
    const ptr = this.ex.qasr_wasm_alloc(indexUint8.byteLength);
    try {
      new Uint8Array(this.mem.buffer, ptr, indexUint8.byteLength).set(indexUint8);
      if (this.ex.qasr_wasm_tracker_load(ptr, indexUint8.byteLength) !== 1) {
        throw new Error("qasr_wasm_tracker_load failed (corrupt quran_index.bin?)");
      }
    } finally {
      this.ex.qasr_wasm_free(ptr);
    }
  }

  resetTracker() {
    this.ex.qasr_wasm_tracker_reset();
  }

  updateTracker(transcriptUtf8) {
    const ptr = this._writeUtf8(transcriptUtf8);
    try {
      const jsonPtr = this.ex.qasr_wasm_tracker_update_json(ptr);
      return JSON.parse(readCString(this.mem, jsonPtr));
    } finally {
      this.ex.qasr_wasm_free(ptr);
    }
  }

  evalTutor(surah, ayahStart, ayahEnd, transcriptUtf8, silentSteps = 0, isFinal = 0) {
    const ptr = this._writeUtf8(transcriptUtf8);
    try {
      const jsonPtr = this.ex.qasr_wasm_tutor_eval_json(
        surah,
        ayahStart,
        ayahEnd,
        ptr,
        silentSteps,
        isFinal ? 1 : 0
      );
      return JSON.parse(readCString(this.mem, jsonPtr));
    } finally {
      this.ex.qasr_wasm_free(ptr);
    }
  }

  getSurahInfo() {
    const jsonPtr = this.ex.qasr_wasm_surah_info_json();
    return JSON.parse(readCString(this.mem, jsonPtr));
  }
}
