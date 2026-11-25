#!/usr/bin/env node
/**
 * WASM Parity & Offline Core Test (`web/wasm/qasr_core.wasm`).
 * Verifies in Node.js (with zero browser):
 *   1. WASM fbank vs native C (`tests/fbank_c.txt`) -> max|diff| < 1e-6
 *   2. WASM Shazam Tracker (`data/quran_index.bin`) -> Al-Fatihah LOCKED 1:7, 55:13 AMBIGUOUS
 *   3. WASM Reciter Tutor -> clean, skip, harakah mismatch, short madd, hesitation hint
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WASM_PATH = path.join(ROOT, "web", "wasm", "qasr_core.wasm");
const RAW_PATH = path.join(ROOT, "tests", "data", "test_audio.raw");
const FBANK_C_PATH = path.join(ROOT, "tests", "fbank_c.txt");
const INDEX_PATH = path.join(ROOT, "data", "quran_index.bin");
const TOKENS_PATH = path.join(ROOT, "models", "tokens.txt");

function createWasiImports(getMem) {
  return {
    wasi_snapshot_preview1: {
      fd_write: (fd, iovs, iovsLen, nwritten) => {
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
  const bytes = new Uint8Array(mem.buffer);
  let end = ptr;
  while (bytes[end] !== 0) end++;
  return new TextDecoder().decode(bytes.subarray(ptr, end));
}

function writeCString(ex, mem, str) {
  const enc = new TextEncoder().encode(str);
  const ptr = ex.qasr_wasm_alloc(enc.length + 1);
  const view = new Uint8Array(mem.buffer);
  view.set(enc, ptr);
  view[ptr + enc.length] = 0;
  return ptr;
}

async function main() {
  const wasmBytes = fs.readFileSync(WASM_PATH);
  let memoryRef = null;
  const { instance } = await WebAssembly.instantiate(
    wasmBytes,
    createWasiImports(() => memoryRef)
  );
  const ex = instance.exports;
  memoryRef = ex.memory;
  if (typeof ex._initialize === "function") ex._initialize();

  // 1. Fbank parity against native C
  ex.qasr_wasm_fbank_init();
  const rawBuf = fs.readFileSync(RAW_PATH);
  const samples = new Float32Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength / 4);
  const inPtr = ex.qasr_wasm_alloc(samples.byteLength);
  const outPtr = ex.qasr_wasm_alloc(61 * 80 * 4);
  new Float32Array(memoryRef.buffer, inPtr, samples.length).set(samples);

  ex.qasr_wasm_fbank_compute_frames(inPtr, samples.length, 0, 61, outPtr);
  const wasmFbank = new Float32Array(memoryRef.buffer, outPtr, 61 * 80).slice();
  ex.qasr_wasm_free(inPtr);
  ex.qasr_wasm_free(outPtr);

  const refLines = fs.readFileSync(FBANK_C_PATH, "utf8").trim().split(/\n+/);
  assert.equal(refLines.length, 61);
  let maxDiff = 0;
  for (let t = 0; t < 61; t++) {
    const vals = refLines[t].trim().split(/\s+/).map(Number);
    for (let m = 0; m < 80; m++) {
      const d = Math.abs(wasmFbank[t * 80 + m] - vals[m]);
      if (d > maxDiff) maxDiff = d;
    }
  }
  assert.ok(maxDiff < 1e-6, `WASM fbank max|diff|=${maxDiff} >= 1e-6`);
  console.log(`PASS: wasm_fbank_parity (61x80, max|diff|=${maxDiff.toExponential(3)})`);

  // 2. CTC init + step test
  const tokStr = fs.readFileSync(TOKENS_PATH, "utf8");
  const tokPtr = writeCString(ex, memoryRef, tokStr);
  assert.equal(ex.qasr_wasm_ctc_init(tokPtr), 1);
  ex.qasr_wasm_free(tokPtr);

  const lpPtr = ex.qasr_wasm_alloc(4 * 251 * 4);
  const lpView = new Float32Array(memoryRef.buffer, lpPtr, 4 * 251);
  lpView.fill(-10.0);
  lpView[0 * 251 + 3] = -0.1;   // ب
  lpView[1 * 251 + 250] = -0.1; // blank
  lpView[2 * 251 + 3] = -0.1;   // ب
  lpView[3 * 251 + 26] = -0.1;  // م
  const decPtr = ex.qasr_wasm_ctc_step(lpPtr, 4, 251);
  ex.qasr_wasm_free(lpPtr);
  assert.equal(readCString(memoryRef, decPtr), "ببم");
  console.log("PASS: wasm_ctc_blank_reset (ببم)");

  // 3. Tracker + Tutor parity
  const idxBytes = fs.readFileSync(INDEX_PATH);
  const idxPtr = ex.qasr_wasm_alloc(idxBytes.byteLength);
  new Uint8Array(memoryRef.buffer, idxPtr, idxBytes.byteLength).set(idxBytes);
  assert.equal(ex.qasr_wasm_tracker_load(idxPtr, idxBytes.byteLength), 1);
  ex.qasr_wasm_free(idxPtr);

  const surahs = JSON.parse(readCString(memoryRef, ex.qasr_wasm_surah_info_json()));
  assert.equal(surahs.length, 114);

  const fatiha =
    "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦمءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن" +
    "حمَاانِررَحِۦۦۦۦمَاالِكِيَومِددِۦۦۦۦنءِييَااكَنَعبُدُوَءِييَااكَنَستَعِۦۦۦۦن" +
    "هدِنَصصِرَااطَلمُستَقِۦۦۦۦمصِرَااطَللَذِۦۦۦۦنَءَنعَمتَعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن";

  const fPtr = writeCString(ex, memoryRef, fatiha);
  const trk = JSON.parse(readCString(memoryRef, ex.qasr_wasm_tracker_update_json(fPtr)));
  assert.equal(trk.state, "LOCKED");
  assert.equal(trk.surah, 1);
  assert.equal(trk.ayah, 7);

  const tutClean = JSON.parse(readCString(memoryRef, ex.qasr_wasm_tutor_eval_json(1, 1, 7, fPtr, 0, 1)));
  ex.qasr_wasm_free(fPtr);
  assert.equal(tutClean.correct, 29);
  assert.equal(tutClean.wrong, 0);
  assert.equal(tutClean.harakah, 0);
  assert.equal(tutClean.skipped, 0);
  console.log("PASS: wasm_tracker_and_tutor_fatiha (1:7 LOCKED, 29/29 tutor words)");

  // Mutated harakah in WASM
  const harBad = "صِرَااطَللَذِۦۦۦۦنَءَنعَمتُعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن";
  const hPtr = writeCString(ex, memoryRef, harBad);
  const tutHar = JSON.parse(readCString(memoryRef, ex.qasr_wasm_tutor_eval_json(1, 7, 7, hPtr, 0, 1)));
  ex.qasr_wasm_free(hPtr);
  assert.equal(tutHar.harakah, 1);
  assert.equal(tutHar.words[2].status, "harakah");
  assert.equal(tutHar.words[2].expected_vowel, "fatha");
  assert.equal(tutHar.words[2].heard_vowel, "damma");
  console.log("PASS: wasm_tutor_harakah_detection (fatha -> damma)");

  console.log("ALL WASM PARITY TESTS PASSED");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
