import { QasrWasm } from "./wasm_bridge.js";
import {
  OrtStreamingEngine,
  SAMPLE_RATE,
  CHUNK_FRAMES,
  STEP_FRAMES,
  STEP_SAMPLES,
  WINDOW_SAMPLES,
} from "./ort_engine.js";
import { getAsset, putAsset, hasCachedModelAndAssets } from "./storage.js";

const ASSET_PATHS = {
  model: "./assets/zipformer_p_arabic_v3.1.int8.onnx",
  index: "./assets/quran_index.bin",
  tokens: "./assets/tokens.txt",
};

const el = {
  offlineBadge: document.getElementById("offline-badge"),
  isolationBadge: document.getElementById("isolation-badge"),
  announcer: document.getElementById("announcer"),
  alertAnnouncer: document.getElementById("alert-announcer"),
  loadStatus: document.getElementById("load-status"),
  loadProgress: document.getElementById("load-progress"),
  btnLoadAssets: document.getElementById("btn-load-assets"),
  modelFileInput: document.getElementById("model-file-input"),
  tabTracker: document.getElementById("tab-tracker"),
  tabTutor: document.getElementById("tab-tutor"),
  panelTracker: document.getElementById("panel-tracker"),
  panelTutor: document.getElementById("panel-tutor"),
  btnMic: document.getElementById("btn-mic"),
  audioFileInput: document.getElementById("audio-file-input"),
  lblAudioFile: document.getElementById("lbl-audio-file"),
  btnReset: document.getElementById("btn-reset"),
  perfReadout: document.getElementById("perf-readout"),
  trackStateBadge: document.getElementById("track-state-badge"),
  trackRef: document.getElementById("track-ref"),
  trackScores: document.getElementById("track-scores"),
  trackAyahText: document.getElementById("track-ayah-text"),
  trackAlt: document.getElementById("track-alt"),
  selectSurah: document.getElementById("select-surah"),
  inputAyahStart: document.getElementById("input-ayah-start"),
  inputAyahEnd: document.getElementById("input-ayah-end"),
  chkAutoFollow: document.getElementById("chk-auto-follow"),
  tutorAcc: document.getElementById("tutor-acc"),
  tutorMadd: document.getElementById("tutor-madd"),
  tutorGhunnah: document.getElementById("tutor-ghunnah"),
  tutorQalqalah: document.getElementById("tutor-qalqalah"),
  tutorWarnings: document.getElementById("tutor-warnings"),
  tutorHint: document.getElementById("tutor-hint"),
  tutorHintText: document.getElementById("tutor-hint-text"),
  tutorWords: document.getElementById("tutor-words"),
  stepCounter: document.getElementById("step-counter"),
  rawTranscript: document.getElementById("raw-transcript"),
};

const state = {
  wasm: null,
  ortEngine: null,
  surahInfo: [],
  ready: false,
  busyFile: false,
  micActive: false,
  audioCtx: null,
  mediaStream: null,
  workletNode: null,
  // Accumulated 16 kHz mono float32 audio for current session
  audioChunks: [],
  audioLen: 0,
  stepIndex: 0,
  lastTranscriptLen: 0,
  silentSteps: 0,
  totalInferMs: 0,
  pumping: false,
  lastLockedKey: "",
};

function announce(msg) {
  el.announcer.textContent = msg;
}

function announceAlert(msg) {
  el.alertAnnouncer.textContent = msg;
}

function setStatusBadge(badgeEl, text, tone) {
  badgeEl.textContent = text;
  badgeEl.className = `badge badge-${tone}`;
}

function setProgress(pct, text) {
  el.loadProgress.value = Math.max(0, Math.min(100, pct));
  if (text) el.loadStatus.textContent = text;
}

async function fetchWithProgress(url, onBytes) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    onBytes(buf.byteLength, total || buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onBytes(received, total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out.buffer;
}

function populateSurahs(surahInfo) {
  state.surahInfo = surahInfo;
  el.selectSurah.replaceChildren();
  for (const s of surahInfo) {
    const opt = document.createElement("option");
    opt.value = String(s.surah);
    opt.textContent = `${s.surah}. ${s.name} (${s.ayahs} āyāt)`;
    el.selectSurah.appendChild(opt);
  }
  el.selectSurah.disabled = false;
  clampAyahInputs();
}

function clampAyahInputs() {
  const sIdx = Number(el.selectSurah.value) || 1;
  const info = state.surahInfo[sIdx - 1];
  const maxAyah = info ? info.ayahs : 286;
  el.inputAyahStart.max = String(maxAyah);
  el.inputAyahEnd.max = String(maxAyah);
  let a1 = Math.max(1, Math.min(maxAyah, Number(el.inputAyahStart.value) || 1));
  let a2 = Math.max(a1, Math.min(maxAyah, Number(el.inputAyahEnd.value) || Math.min(maxAyah, a1 + 6)));
  el.inputAyahStart.value = String(a1);
  el.inputAyahEnd.value = String(a2);
}

function enableControls(enabled) {
  state.ready = enabled;
  el.btnMic.disabled = !enabled;
  el.audioFileInput.disabled = !enabled;
  el.lblAudioFile.setAttribute("aria-disabled", enabled ? "false" : "true");
  el.btnReset.disabled = !enabled;
}

async function initializeEngine(customModelBuffer = null) {
  el.btnLoadAssets.disabled = true;
  try {
    setProgress(5, "Loading C99 WASM DSP + Tracker + Tutor core…");
    if (!state.wasm) {
      state.wasm = await QasrWasm.load("./wasm/qasr_core.wasm");
    }

    let tokensText = await getAsset("tokens");
    if (!tokensText) {
      setProgress(15, "Downloading tokens.txt…");
      const resp = await fetch(ASSET_PATHS.tokens);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching tokens.txt`);
      tokensText = await resp.text();
      await putAsset("tokens", tokensText);
    }
    state.wasm.initCtc(tokensText);

    let indexBuf = await getAsset("index");
    if (!indexBuf) {
      setProgress(25, "Downloading quran_index.bin (6,236 āyāt)…");
      indexBuf = await fetchWithProgress(ASSET_PATHS.index, (got, tot) => {
        const frac = tot ? got / tot : 0.5;
        setProgress(25 + frac * 15, `Downloading quran_index.bin (${(got / 1e6).toFixed(1)} MB)…`);
      });
      await putAsset("index", new Uint8Array(indexBuf));
    }
    const indexBytes = indexBuf instanceof Uint8Array ? indexBuf : new Uint8Array(indexBuf);
    state.wasm.loadTrackerIndex(indexBytes);
    populateSurahs(state.wasm.getSurahInfo());

    let modelBuf = customModelBuffer ?? (await getAsset("model"));
    if (!modelBuf) {
      setProgress(45, "Downloading Zipformer INT8 ONNX model (~70 MB, cached once)…");
      modelBuf = await fetchWithProgress(ASSET_PATHS.model, (got, tot) => {
        const frac = tot ? got / tot : 0.3;
        setProgress(45 + frac * 45, `Downloading model (${(got / 1e6).toFixed(1)} MB)…`);
      });
      await putAsset("model", modelBuf);
    } else if (customModelBuffer) {
      await putAsset("model", customModelBuffer);
    }

    setProgress(92, "Compiling ONNX Runtime Web WASM graph…");
    state.ortEngine = await OrtStreamingEngine.create(modelBuf);

    setProgress(100, "Offline engine ready (cached in IndexedDB).");
    setStatusBadge(el.offlineBadge, "Offline Ready (IndexedDB)", "ok");
    enableControls(true);
    resetSession();
    announce("Quran ASR offline engine ready.");
  } catch (err) {
    setProgress(0, `Error: ${err.message}`);
    setStatusBadge(el.offlineBadge, "Load Failed", "err");
    announceAlert(`Failed to initialize engine: ${err.message}`);
  } finally {
    el.btnLoadAssets.disabled = false;
  }
}

function resetSession() {
  state.audioChunks = [];
  state.audioLen = 0;
  state.stepIndex = 0;
  state.lastTranscriptLen = 0;
  state.silentSteps = 0;
  state.totalInferMs = 0;
  state.lastLockedKey = "";

  if (state.wasm) {
    state.wasm.resetCtc();
    state.wasm.resetTracker();
  }
  if (state.ortEngine) {
    state.ortEngine.resetStates();
  }

  el.stepCounter.textContent = "0 steps";
  el.perfReadout.textContent = "Ready";
  el.rawTranscript.textContent = "Waiting for audio…";

  setStatusBadge(el.trackStateBadge, "SEARCHING", "neutral");
  el.trackRef.textContent = "—";
  el.trackScores.textContent = "Speak or load an audio clip to lock onto any āyah.";
  el.trackAyahText.textContent = "";
  el.trackAlt.textContent = "";

  el.tutorAcc.textContent = "—";
  el.tutorMadd.textContent = "0";
  el.tutorGhunnah.textContent = "0 / 0";
  el.tutorQalqalah.textContent = "0 / 0";
  el.tutorWarnings.hidden = true;
  el.tutorWarnings.textContent = "";
  el.tutorHint.hidden = true;
  el.tutorHintText.textContent = "";
  el.tutorWords.replaceChildren();
}

function flattenAudioWindow(endSampleCount) {
  const out = new Float32Array(endSampleCount);
  let offset = 0;
  for (const chunk of state.audioChunks) {
    if (offset >= endSampleCount) break;
    const take = Math.min(chunk.length, endSampleCount - offset);
    out.set(chunk.subarray(0, take), offset);
    offset += take;
  }
  return out;
}

function renderTracker(track) {
  const tone =
    track.state === "LOCKED" ? "ok" : track.state === "AMBIGUOUS" ? "warn" : "neutral";
  setStatusBadge(el.trackStateBadge, track.state, tone);

  if (track.surah > 0) {
    el.trackRef.textContent = `${track.surah}:${track.ayah} (${track.surah_name}) — word ${track.word_index}/${track.word_count}`;
    el.trackScores.textContent = `score ${track.score.toFixed(2)} | margin ${track.margin.toFixed(2)} | matched ${track.matched_chars} chars`;
    el.trackAyahText.textContent = track.ayah_text || "";
    el.trackAlt.textContent =
      track.state === "AMBIGUOUS" && track.alt_surah > 0
        ? `Alternate candidate: ${track.alt_surah}:${track.alt_ayah}`
        : "";
    if (track.state === "LOCKED") {
      const key = `${track.surah}:${track.ayah}`;
      if (key !== state.lastLockedKey) {
        state.lastLockedKey = key;
        announce(`Locked onto verse ${track.surah}:${track.ayah}`);
      }
      if (el.chkAutoFollow.checked) {
        el.selectSurah.value = String(track.surah);
        el.inputAyahStart.value = String(track.ayah);
        el.inputAyahEnd.value = String(track.ayah);
        clampAyahInputs();
      }
    }
  } else {
    el.trackRef.textContent = "Listening…";
    el.trackScores.textContent = `score ${track.score.toFixed(2)} | margin ${track.margin.toFixed(2)}`;
    el.trackAyahText.textContent = "";
    el.trackAlt.textContent = "";
  }
}

function renderTutor(report) {
  if (!report || !report.num_words) return;
  const pct = (report.word_accuracy * 100).toFixed(1);
  el.tutorAcc.textContent = `${pct}% (${report.correct}/${report.num_words})`;
  const tw = report.tajwid;
  el.tutorMadd.textContent = `${tw.max_madd_counts} counts (long ${tw.heard_madd_long}/${tw.expected_madd_long})`;
  el.tutorGhunnah.textContent = `${tw.heard_ghunnah} / ${tw.expected_ghunnah}`;
  el.tutorQalqalah.textContent = `${tw.heard_qalqalah} / ${tw.expected_qalqalah}`;

  if (tw.madd_short_warning) {
    el.tutorWarnings.hidden = false;
    el.tutorWarnings.textContent = "Tajwīd warning: madd held shorter than expected (consider elongating 4–6 harakāt).";
  } else {
    el.tutorWarnings.hidden = true;
    el.tutorWarnings.textContent = "";
  }

  if (report.hesitating && report.hint) {
    el.tutorHint.hidden = false;
    el.tutorHintText.textContent = report.hint;
  } else {
    el.tutorHint.hidden = true;
    el.tutorHintText.textContent = "";
  }

  const pills = [];
  for (const w of report.words) {
    const span = document.createElement("span");
    span.className = `word-pill status-${w.status}`;
    span.textContent = w.text;
    span.title = `${w.surah}:${w.ayah}#${w.word_index} [${w.status}] exp=${w.expected_vowel} heard=${w.heard_vowel} match=${w.match_ratio.toFixed(2)}`;
    pills.push(span);
  }
  el.tutorWords.replaceChildren(...pills);
}

function refreshTutor(isFinal = 0) {
  if (!state.wasm) return;
  const surah = Number(el.selectSurah.value) || 1;
  const a1 = Number(el.inputAyahStart.value) || 1;
  const a2 = Number(el.inputAyahEnd.value) || a1;
  const transcript = state.wasm.ctcTranscript();
  if (!transcript && !isFinal) return;
  const report = state.wasm.evalTutor(surah, a1, a2, transcript, state.silentSteps, isFinal);
  renderTutor(report);
}

async function runAvailableSteps(isFinalFlush = false) {
  if (!state.ready) return;

  for (;;) {
    const needed = state.stepIndex * STEP_SAMPLES + WINDOW_SAMPLES;
    if (state.audioLen < needed) {
      if (!isFinalFlush) break;
      // Only run a final partial window if at least one unconsumed step of samples exists
      const minStart = state.stepIndex * STEP_SAMPLES;
      if (state.audioLen <= minStart) break;
      const pad = new Float32Array(needed - state.audioLen);
      state.audioChunks.push(pad);
      state.audioLen += pad.length;
    }

    const t0 = performance.now();
    const firstFrame = state.stepIndex * STEP_FRAMES;
    const samples = flattenAudioWindow(needed);
    const fbank = state.wasm.computeFbankFrames(samples, firstFrame, CHUNK_FRAMES);
    const { data, numFrames, vocabSize } = await state.ortEngine.runStep(fbank);
    const transcript = state.wasm.ctcStep(data, numFrames, vocabSize);
    const dt = performance.now() - t0;

    state.totalInferMs += dt;
    state.stepIndex += 1;

    if (transcript.length === state.lastTranscriptLen) {
      state.silentSteps += 1;
    } else {
      state.silentSteps = 0;
      state.lastTranscriptLen = transcript.length;
    }

    const audioSec = (state.stepIndex * STEP_SAMPLES) / SAMPLE_RATE;
    const rtf = audioSec > 0 ? (state.totalInferMs / 1000) / audioSec : 0;
    el.stepCounter.textContent = `${state.stepIndex} steps (${audioSec.toFixed(1)}s)`;
    el.perfReadout.textContent = `${dt.toFixed(1)} ms/step | RTF ${rtf.toFixed(3)}`;
    el.rawTranscript.textContent = transcript || "…";

    const track = state.wasm.updateTracker(transcript);
    renderTracker(track);
    refreshTutor(0);

    // Yield briefly so the browser stays responsive during file decode
    if (state.busyFile && state.stepIndex % 2 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  if (isFinalFlush) {
    refreshTutor(1);
    announce("Audio analysis complete.");
  }
}

async function decodeFileTo16kMono(file) {
  const arrayBuf = await file.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuf);
    if (decoded.sampleRate === SAMPLE_RATE && decoded.numberOfChannels === 1) {
      return decoded.getChannelData(0).slice();
    }
    const targetLen = Math.ceil(decoded.duration * SAMPLE_RATE);
    const offline = new OfflineAudioContext(1, targetLen, SAMPLE_RATE);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0).slice();
  } finally {
    await ctx.close();
  }
}

async function handleAudioFile(file) {
  if (!state.ready || state.busyFile) return;
  if (state.micActive) await stopMic();

  state.busyFile = true;
  el.btnMic.disabled = true;
  el.perfReadout.textContent = `Decoding ${file.name}…`;
  try {
    resetSession();
    const mono16k = await decodeFileTo16kMono(file);
    // Add right tail silence (~0.64s) matching native CLI flush
    const tail = new Float32Array(Math.floor(SAMPLE_RATE * 0.64));
    state.audioChunks.push(mono16k, tail);
    state.audioLen = mono16k.length + tail.length;
    await runAvailableSteps(true);
  } catch (err) {
    el.perfReadout.textContent = `Audio error: ${err.message}`;
    announceAlert(`Audio processing failed: ${err.message}`);
  } finally {
    state.busyFile = false;
    el.btnMic.disabled = false;
    el.audioFileInput.value = "";
  }
}

async function pumpMicQueue() {
  if (state.pumping) return;
  state.pumping = true;
  try {
    await runAvailableSteps(false);
  } finally {
    state.pumping = false;
  }
}

async function startMic() {
  if (!state.ready || state.micActive) return;
  try {
    resetSession();
    state.mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    state.audioCtx = new AudioContext();
    await state.audioCtx.audioWorklet.addModule("./js/audio_worklet.js");
    const source = state.audioCtx.createMediaStreamSource(state.mediaStream);
    state.workletNode = new AudioWorkletNode(state.audioCtx, "downsample-16k-processor");
    state.workletNode.port.onmessage = (event) => {
      const chunk = new Float32Array(event.data);
      state.audioChunks.push(chunk);
      state.audioLen += chunk.length;
      void pumpMicQueue();
    };
    source.connect(state.workletNode);
    // Connect to silent gain node so some browsers keep AudioWorklet running without feedback
    const zeroGain = state.audioCtx.createGain();
    zeroGain.gain.value = 0;
    state.workletNode.connect(zeroGain);
    zeroGain.connect(state.audioCtx.destination);

    state.micActive = true;
    el.btnMic.textContent = "Stop Microphone";
    el.perfReadout.textContent = "Microphone active…";
    announce("Microphone capture started.");
  } catch (err) {
    await stopMic();
    announceAlert(`Microphone error: ${err.message}`);
    el.perfReadout.textContent = `Mic error: ${err.message}`;
  }
}

async function stopMic() {
  state.micActive = false;
  if (state.workletNode) {
    state.workletNode.disconnect();
    state.workletNode = null;
  }
  if (state.mediaStream) {
    for (const track of state.mediaStream.getTracks()) track.stop();
    state.mediaStream = null;
  }
  if (state.audioCtx) {
    await state.audioCtx.close();
    state.audioCtx = null;
  }
  el.btnMic.textContent = "Start Microphone";
  if (state.ready && state.audioLen > 0) {
    await runAvailableSteps(true);
  }
  announce("Microphone stopped.");
}

function selectTab(mode) {
  const isTracker = mode === "tracker";
  el.tabTracker.setAttribute("aria-selected", String(isTracker));
  el.tabTutor.setAttribute("aria-selected", String(!isTracker));
  el.tabTracker.classList.toggle("active", isTracker);
  el.tabTutor.classList.toggle("active", !isTracker);
  el.panelTracker.hidden = !isTracker;
  el.panelTutor.hidden = isTracker;
}

function setupEvents() {
  el.btnLoadAssets.addEventListener("click", () => void initializeEngine());

  el.modelFileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const buf = await file.arrayBuffer();
    await initializeEngine(buf);
    el.modelFileInput.value = "";
  });

  el.tabTracker.addEventListener("click", () => selectTab("tracker"));
  el.tabTutor.addEventListener("click", () => selectTab("tutor"));

  el.btnMic.addEventListener("click", () => {
    if (state.micActive) {
      void stopMic();
    } else {
      void startMic();
    }
  });

  el.audioFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) void handleAudioFile(file);
  });

  el.btnReset.addEventListener("click", () => {
    if (state.micActive) void stopMic();
    resetSession();
    announce("Session reset.");
  });

  el.selectSurah.addEventListener("change", () => {
    clampAyahInputs();
    refreshTutor(0);
  });
  el.inputAyahStart.addEventListener("change", () => {
    clampAyahInputs();
    refreshTutor(0);
  });
  el.inputAyahEnd.addEventListener("change", () => {
    clampAyahInputs();
    refreshTutor(0);
  });
}

async function boot() {
  setStatusBadge(
    el.isolationBadge,
    self.crossOriginIsolated ? "WASM MT (COOP/COEP)" : "WASM 1T",
    self.crossOriginIsolated ? "ok" : "warn"
  );

  if ("serviceWorker" in navigator) {
    try {
      await navigator.serviceWorker.register("./sw.js");
    } catch {
      // Service worker registration optional on non-HTTPS non-localhost origins
    }
  }

  setupEvents();

  const cached = await hasCachedModelAndAssets();
  if (cached) {
    setStatusBadge(el.offlineBadge, "Cached in IndexedDB", "ok");
    void initializeEngine();
  } else {
    setStatusBadge(el.offlineBadge, "Not Cached Yet", "neutral");
  }
}

void boot();
