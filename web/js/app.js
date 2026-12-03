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
import {
  loadHistory,
  pushSession,
  clearHistory,
  loadReview,
  upsertReview,
  removeReview,
  clearReview,
  loadTheme,
  saveTheme,
} from "./session_store.js";

const ASSET_PATHS = {
  model: "./assets/zipformer_p_arabic_v3.1.int8.onnx",
  index: "./assets/quran_index.bin",
  tokens: "./assets/tokens.txt",
};

const el = {
  offlineBadge: document.getElementById("offline-badge"),
  isolationBadge: document.getElementById("isolation-badge"),
  themeToggle: document.getElementById("theme-toggle"),
  announcer: document.getElementById("announcer"),
  alertAnnouncer: document.getElementById("alert-announcer"),
  loadStatus: document.getElementById("load-status"),
  loadProgress: document.getElementById("load-progress"),
  btnLoadAssets: document.getElementById("btn-load-assets"),
  modelFileInput: document.getElementById("model-file-input"),
  errorBanner: document.getElementById("error-banner"),
  errorTitle: document.getElementById("error-title"),
  errorDetail: document.getElementById("error-detail"),
  btnRetry: document.getElementById("btn-retry"),
  tabTracker: document.getElementById("tab-tracker"),
  tabTutor: document.getElementById("tab-tutor"),
  panelTracker: document.getElementById("panel-tracker"),
  panelTutor: document.getElementById("panel-tutor"),
  btnMic: document.getElementById("btn-mic"),
  micLabel: document.getElementById("mic-label"),
  audioFileInput: document.getElementById("audio-file-input"),
  lblAudioFile: document.getElementById("lbl-audio-file"),
  btnReset: document.getElementById("btn-reset"),
  perfReadout: document.getElementById("perf-readout"),
  waveCanvas: document.getElementById("wave-canvas"),
  sessionState: document.getElementById("session-state"),
  trackStateBadge: document.getElementById("track-state-badge"),
  trackRef: document.getElementById("track-ref"),
  trackScores: document.getElementById("track-scores"),
  trackAyahText: document.getElementById("track-ayah-text"),
  trackAlt: document.getElementById("track-alt"),
  sparkLine: document.getElementById("lock-spark-line"),
  scoreValue: document.getElementById("lock-score-value"),
  selectSurah: document.getElementById("select-surah"),
  inputAyahStart: document.getElementById("input-ayah-start"),
  inputAyahEnd: document.getElementById("input-ayah-end"),
  chkAutoFollow: document.getElementById("chk-auto-follow"),
  tutorAcc: document.getElementById("tutor-acc"),
  tutorAccBar: document.getElementById("tutor-acc-bar"),
  tutorMadd: document.getElementById("tutor-madd"),
  tutorGhunnah: document.getElementById("tutor-ghunnah"),
  tutorQalqalah: document.getElementById("tutor-qalqalah"),
  tutorWarnings: document.getElementById("tutor-warnings"),
  tutorHint: document.getElementById("tutor-hint"),
  tutorHintText: document.getElementById("tutor-hint-text"),
  tutorWords: document.getElementById("tutor-words"),
  tutorEmpty: document.getElementById("tutor-empty"),
  stepCounter: document.getElementById("step-counter"),
  rawTranscript: document.getElementById("raw-transcript"),
  transcriptSkeleton: document.getElementById("transcript-skeleton"),
  btnExport: document.getElementById("btn-export"),
  statInfer: document.getElementById("stat-infer"),
  statRtf: document.getElementById("stat-rtf"),
  statAudio: document.getElementById("stat-audio"),
  statLocks: document.getElementById("stat-locks"),
  reviewList: document.getElementById("review-list"),
  reviewEmpty: document.getElementById("review-empty"),
  reviewClear: document.getElementById("review-clear"),
  historyList: document.getElementById("history-list"),
  historyEmpty: document.getElementById("history-empty"),
  historyCount: document.getElementById("history-count"),
  historyClear: document.getElementById("history-clear"),
};

const state = {
  wasm: null,
  ortEngine: null,
  surahInfo: [],
  ready: false,
  busyFile: false,
  initializing: false,
  micActive: false,
  audioCtx: null,
  mediaStream: null,
  workletNode: null,
  audioChunks: [],
  audioLen: 0,
  stepIndex: 0,
  lastTranscriptLen: 0,
  silentSteps: 0,
  totalInferMs: 0,
  pumping: false,
  lastLockedKey: "",
  locks: 0,
  scores: [],
  lastTrack: null,
  lastReport: null,
  waveRaf: 0,
  accentColor: "",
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
  const clamped = Math.max(0, Math.min(100, pct));
  el.loadProgress.value = clamped;
  el.loadProgress.textContent = `${Math.round(clamped)}%`;
  if (text) el.loadStatus.textContent = text;
}

function showError(title, detail) {
  el.errorTitle.textContent = title;
  el.errorDetail.textContent = detail;
  el.errorBanner.hidden = false;
}

function hideError() {
  el.errorBanner.hidden = true;
}

function setSessionState(text, live = false) {
  el.sessionState.textContent = text;
  el.sessionState.classList.toggle("live", live);
}

function setBusyVisual(busy) {
  el.transcriptSkeleton.hidden = !busy;
  el.rawTranscript.style.visibility = busy ? "hidden" : "visible";
}

/* ---------------- theme ---------------- */

function applyTheme(mode) {
  document.documentElement.dataset.theme = mode;
  const dark =
    mode === "dark" ||
    (mode === "auto" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  el.themeToggle.setAttribute("aria-pressed", String(dark));
  el.themeToggle.title = dark ? "Switch to light theme" : "Switch to dark theme";
  state.accentColor = "";
}

function setupTheme() {
  applyTheme(loadTheme());
  el.themeToggle.addEventListener("click", () => {
    const isDark = el.themeToggle.getAttribute("aria-pressed") === "true";
    const next = isDark ? "light" : "dark";
    saveTheme(next);
    applyTheme(next);
    el.themeToggle.dispatchEvent(new Event("themechange"));
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (document.documentElement.dataset.theme === "auto") applyTheme("auto");
  });
}

/* ---------------- assets ---------------- */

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
  const a1 = Math.max(1, Math.min(maxAyah, Number(el.inputAyahStart.value) || 1));
  const a2 = Math.max(a1, Math.min(maxAyah, Number(el.inputAyahEnd.value) || Math.min(maxAyah, a1 + 6)));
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
  if (state.initializing) return;
  state.initializing = true;
  el.btnLoadAssets.disabled = true;
  hideError();
  try {
    setProgress(5, "Loading C99 WASM DSP, tracker and tutor core…");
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

    setProgress(100, "Offline engine ready — cached in IndexedDB.");
    setStatusBadge(el.offlineBadge, "Offline ready", "ok");
    enableControls(true);
    resetSession();
    setSessionState("Idle · engine ready");
    announce("Quran ASR offline engine ready.");
  } catch (err) {
    setProgress(0, "Engine load failed.");
    setStatusBadge(el.offlineBadge, "Load failed", "err");
    showError("Engine could not start", err.message);
    setSessionState("Idle · engine not loaded");
    announceAlert(`Failed to initialize engine: ${err.message}`);
  } finally {
    el.btnLoadAssets.disabled = false;
    state.initializing = false;
  }
}

/* ---------------- session lifecycle ---------------- */

function resetSession() {
  state.audioChunks = [];
  state.audioLen = 0;
  state.stepIndex = 0;
  state.lastTranscriptLen = 0;
  state.silentSteps = 0;
  state.totalInferMs = 0;
  state.lastLockedKey = "";
  state.locks = 0;
  state.scores = [];
  state.lastTrack = null;
  state.lastReport = null;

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
  el.btnExport.disabled = true;
  setBusyVisual(false);
  setSessionState("Idle · engine ready");
  if (!state.micActive) {
    el.micLabel.textContent = "Start listening";
  }

  setStatusBadge(el.trackStateBadge, "SEARCHING", "neutral");
  el.trackRef.textContent = "—";
  el.trackScores.textContent = "Waiting for audio.";
  el.trackAyahText.textContent = "";
  el.trackAlt.textContent = "";
  drawSparkline();
  el.scoreValue.textContent = "0.00";

  el.statInfer.textContent = "—";
  el.statRtf.textContent = "—";
  el.statAudio.textContent = "0.0s";
  el.statLocks.textContent = "0";

  el.tutorAcc.textContent = "—";
  el.tutorAccBar.style.width = "0%";
  el.tutorMadd.textContent = "0";
  el.tutorGhunnah.textContent = "0 / 0";
  el.tutorQalqalah.textContent = "0 / 0";
  el.tutorWarnings.hidden = true;
  el.tutorWarnings.textContent = "";
  el.tutorHint.hidden = true;
  el.tutorHintText.textContent = "";
  el.tutorWords.replaceChildren();
  el.tutorEmpty.hidden = false;

  clearWave();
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

/* ---------------- verse lock + sparkline ---------------- */

function drawSparkline() {
  const scores = state.scores;
  if (!scores.length) {
    el.sparkLine.setAttribute("points", "");
    return;
  }
  const width = 120;
  const height = 32;
  const step = scores.length > 1 ? width / (scores.length - 1) : width;
  const points = scores.map((s, i) => {
    const x = (scores.length > 1 ? i * step : width).toFixed(1);
    const y = (height - Math.max(0, Math.min(1, s)) * height).toFixed(1);
    return `${x},${y}`;
  });
  el.sparkLine.setAttribute("points", points.join(" "));
}

function renderTracker(track) {
  state.lastTrack = track;
  state.scores.push(Number(track.score) || 0);
  if (state.scores.length > 48) state.scores.shift();
  drawSparkline();
  el.scoreValue.textContent = (Number(track.score) || 0).toFixed(2);

  const tone =
    track.state === "LOCKED" ? "ok" : track.state === "AMBIGUOUS" ? "warn" : "neutral";
  setStatusBadge(el.trackStateBadge, track.state, tone);

  if (track.surah > 0) {
    el.trackRef.textContent = `${track.surah}:${track.ayah} · ${track.surah_name}`;
    el.trackScores.textContent = `word ${track.word_index}/${track.word_count} · margin ${track.margin.toFixed(2)} · ${track.matched_chars} chars matched`;
    el.trackAyahText.textContent = track.ayah_text || "";
    el.trackAlt.textContent =
      track.state === "AMBIGUOUS" && track.alt_surah > 0
        ? `Alternate candidate: ${track.alt_surah}:${track.alt_ayah}`
        : "";
    if (track.state === "LOCKED") {
      const key = `${track.surah}:${track.ayah}`;
      if (key !== state.lastLockedKey) {
        state.lastLockedKey = key;
        state.locks += 1;
        el.statLocks.textContent = String(state.locks);
        el.trackStateBadge.classList.remove("badge-lock");
        void el.trackStateBadge.offsetWidth;
        el.trackStateBadge.classList.add("badge-lock");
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
    el.trackScores.textContent = `score ${track.score.toFixed(2)} · margin ${track.margin.toFixed(2)}`;
    el.trackAyahText.textContent = "";
    el.trackAlt.textContent = "";
  }
}

/* ---------------- tutor ---------------- */

function renderTutor(report) {
  if (!report || !report.num_words) return;
  state.lastReport = report;
  const pct = (report.word_accuracy * 100).toFixed(1);
  el.tutorAcc.textContent = `${pct}%`;
  el.tutorAccBar.style.width = `${Math.max(0, Math.min(100, report.word_accuracy * 100))}%`;
  el.tutorAcc.title = `${report.correct}/${report.num_words} words matched`;
  const tw = report.tajwid;
  el.tutorMadd.textContent = String(tw.max_madd_counts);
  el.tutorMadd.title = `long ${tw.heard_madd_long}/${tw.expected_madd_long}`;
  el.tutorGhunnah.textContent = `${tw.heard_ghunnah} / ${tw.expected_ghunnah}`;
  el.tutorQalqalah.textContent = `${tw.heard_qalqalah} / ${tw.expected_qalqalah}`;

  if (tw.madd_short_warning) {
    el.tutorWarnings.hidden = false;
    el.tutorWarnings.textContent = "Madd held shorter than expected — elongate to 4–6 harakāt.";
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
    span.title = `${w.surah}:${w.ayah} word ${w.word_index} · ${w.status} · expected ${w.expected_vowel}, heard ${w.heard_vowel} · match ${w.match_ratio.toFixed(2)}`;
    pills.push(span);
  }
  el.tutorWords.replaceChildren(...pills);
  el.tutorEmpty.hidden = pills.length > 0;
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

/* ---------------- inference loop ---------------- */

async function runAvailableSteps(isFinalFlush = false) {
  if (!state.ready) return;

  for (;;) {
    const needed = state.stepIndex * STEP_SAMPLES + WINDOW_SAMPLES;
    if (state.audioLen < needed) {
      if (!isFinalFlush) break;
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
    el.stepCounter.textContent = `${state.stepIndex} steps`;
    el.perfReadout.textContent = `${dt.toFixed(1)} ms/step · RTF ${rtf.toFixed(3)}`;
    el.statInfer.textContent = dt.toFixed(1);
    el.statRtf.textContent = rtf.toFixed(3);
    el.statAudio.textContent = `${audioSec.toFixed(1)}s`;
    el.rawTranscript.textContent = transcript || "…";
    el.btnExport.disabled = transcript.length === 0;

    const track = state.wasm.updateTracker(transcript);
    renderTracker(track);
    refreshTutor(0);

    if (state.busyFile && state.stepIndex % 2 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  if (isFinalFlush) {
    refreshTutor(1);
    setBusyVisual(false);
    finalizeSession();
    announce("Audio analysis complete.");
  }
}

/* ---------------- session records ---------------- */

function finalizeSession() {
  const steps = state.stepIndex;
  if (steps < 4) return;

  const transcript = state.wasm ? state.wasm.ctcTranscript() : "";
  const audioSec = (steps * STEP_SAMPLES) / SAMPLE_RATE;
  const track = state.lastTrack || {};
  const report = state.lastReport;
  const accuracy = report ? report.word_accuracy : null;
  const missing = report
    ? report.words.filter((w) => w.status === "wrong" || w.status === "skipped").length
    : 0;

  const entry = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    at: new Date().toISOString(),
    surah: track.surah || null,
    ayah: track.ayah || null,
    surahName: track.surah_name || "",
    ayahText: track.ayah_text || "",
    steps,
    audioSec: Number(audioSec.toFixed(1)),
    accuracy: accuracy === null ? null : Number(accuracy.toFixed(3)),
    missing,
    transcript,
  };
  renderHistory(pushSession(entry));

  const flagged = report && report.tajwid && report.tajwid.madd_short_warning;
  if (entry.surah && (missing > 0 || flagged)) {
    const reason = flagged
      ? "Madd held short"
      : `${missing} word${missing === 1 ? "" : "s"} to correct`;
    renderReview(
      upsertReview({
        key: `${entry.surah}:${entry.ayah}`,
        surah: entry.surah,
        ayah: entry.ayah,
        surahName: entry.surahName,
        text: entry.ayahText,
        reason,
      })
    );
  }
}

function surahLabel(surah, name) {
  return name ? `Sūrah ${surah} · ${name}` : `Sūrah ${surah}`;
}

function renderHistory(list) {
  el.historyCount.textContent = String(list.length);
  el.historyClear.hidden = list.length === 0;
  el.historyEmpty.hidden = list.length > 0;
  el.historyList.replaceChildren();
  for (const item of list) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.title = "Load this reference into the tutor";

    const main = document.createElement("span");
    main.className = "history-item-main";
    const ref = document.createElement("span");
    ref.className = "history-ref";
    ref.textContent = item.surah ? `${item.surah}:${item.ayah}` : "Unmatched";
    const meta = document.createElement("span");
    meta.className = "history-meta";
    const when = new Date(item.at);
    const time = when.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const acc = item.accuracy === null ? "no tutor pass" : `${Math.round(item.accuracy * 100)}% words`;
    meta.textContent = `${time} · ${item.audioSec}s audio · ${acc}`;
    main.append(ref, meta);

    const chip = document.createElement("span");
    chip.className = `chip${item.missing === 0 ? " chip-ok" : ""}`;
    chip.textContent = item.missing === 0 ? "clean" : `${item.missing} fix`;
    btn.append(main, chip);
    btn.addEventListener("click", () => {
      if (!item.surah) return;
      loadReferenceInto(item.surah, item.ayah);
    });
    li.appendChild(btn);
    el.historyList.appendChild(li);
  }
}

function renderReview(list) {
  el.reviewClear.hidden = list.length === 0;
  el.reviewEmpty.hidden = list.length > 0;
  el.reviewList.replaceChildren();
  for (const item of list) {
    const li = document.createElement("li");
    li.className = "review-item";

    const main = document.createElement("div");
    main.className = "review-item-main";
    const ref = document.createElement("span");
    ref.className = "review-ref";
    ref.textContent = `${item.surah}:${item.ayah} · ${surahLabel(item.surah, item.surahName)}`;
    const reason = document.createElement("span");
    reason.className = "review-reason";
    reason.textContent = item.reason;
    main.append(ref, reason);
    if (item.text) {
      const ar = document.createElement("span");
      ar.className = "review-arabic";
      ar.lang = "ar";
      ar.dir = "rtl";
      ar.textContent = item.text;
      main.appendChild(ar);
    }

    const actions = document.createElement("div");
    actions.className = "panel-tools";
    const practise = document.createElement("button");
    practise.type = "button";
    practise.className = "btn btn-secondary btn-sm";
    practise.textContent = "Practise";
    practise.addEventListener("click", () => loadReferenceInto(item.surah, item.ayah));
    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.className = "btn btn-ghost btn-sm";
    dismiss.textContent = "Done";
    dismiss.title = `Remove ${item.surah}:${item.ayah} from the list`;
    dismiss.addEventListener("click", () => renderReview(removeReview(item.key)));
    actions.append(practise, dismiss);

    li.append(main, actions);
    el.reviewList.appendChild(li);
  }
}

function loadReferenceInto(surah, ayah) {
  if (!state.ready) {
    announce("Load the offline engine first.");
    return;
  }
  selectTab("tutor");
  el.selectSurah.value = String(surah);
  clampAyahInputs();
  el.inputAyahStart.value = String(ayah);
  el.inputAyahEnd.value = String(ayah);
  clampAyahInputs();
  refreshTutor(1);
  document.getElementById("panel-tutor").scrollIntoView({ block: "center", behavior: "smooth" });
  announce(`Tutor set to ${surah}:${ayah}.`);
}

/* ---------------- waveform ---------------- */

function accentColor() {
  if (!state.accentColor) {
    const value = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim();
    state.accentColor = value || "#0b5fbf";
  }
  return state.accentColor;
}

function recentSamples(maxSamples) {
  const parts = [];
  let need = maxSamples;
  for (let i = state.audioChunks.length - 1; i >= 0 && need > 0; i--) {
    const chunk = state.audioChunks[i];
    const take = Math.min(chunk.length, need);
    parts.push(chunk.subarray(chunk.length - take));
    need -= take;
  }
  return parts.reverse();
}

function sizeCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return dpr;
}

function clearWave() {
  const canvas = el.waveCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  sizeCanvas(canvas);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  ctx.strokeStyle =
    getComputedStyle(document.documentElement).getPropertyValue("--border-strong").trim() || "#c2ced7";
  ctx.lineWidth = 1 * dpr;
  ctx.beginPath();
  ctx.moveTo(0, canvas.height / 2);
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
}

function drawWave() {
  const canvas = el.waveCanvas;
  if (!canvas) return;
  const dpr = sizeCanvas(canvas);
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const parts = recentSamples(SAMPLE_RATE * 1.4);
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  if (!total) {
    clearWave();
    return;
  }
  const samples = new Float32Array(total);
  let offset = 0;
  for (const p of parts) {
    samples.set(p, offset);
    offset += p.length;
  }

  const bars = Math.max(24, Math.floor(w / (5 * dpr)));
  const per = Math.floor(samples.length / bars) || 1;
  const barW = 3 * dpr;
  const gap = 2 * dpr;
  ctx.fillStyle = accentColor();
  for (let i = 0; i < bars; i++) {
    let sum = 0;
    const start = i * per;
    for (let j = start; j < start + per && j < samples.length; j++) {
      sum += samples[j] * samples[j];
    }
    const rms = Math.sqrt(sum / per);
    const amp = Math.min(1, rms * 6);
    const barH = Math.max(2 * dpr, amp * (h - 4 * dpr));
    const x = i * (barW + gap);
    if (x + barW > w) break;
    ctx.fillRect(x, (h - barH) / 2, barW, barH);
  }
}

function startWaveLoop() {
  cancelAnimationFrame(state.waveRaf);
  const tick = () => {
    drawWave();
    if (state.micActive || state.busyFile) {
      state.waveRaf = requestAnimationFrame(tick);
    }
  };
  state.waveRaf = requestAnimationFrame(tick);
}

function stopWaveLoop() {
  cancelAnimationFrame(state.waveRaf);
  state.waveRaf = 0;
  drawWave();
}

/* ---------------- audio input ---------------- */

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
  resetSession();
  setBusyVisual(true);
  setSessionState(`Analysing ${file.name}`, true);
  el.perfReadout.textContent = `Decoding ${file.name}…`;
  startWaveLoop();
  try {
    const mono16k = await decodeFileTo16kMono(file);
    const tail = new Float32Array(Math.floor(SAMPLE_RATE * 0.64));
    state.audioChunks.push(mono16k, tail);
    state.audioLen = mono16k.length + tail.length;
    await runAvailableSteps(true);
    setSessionState(`Analysed ${file.name}`, false);
  } catch (err) {
    setBusyVisual(false);
    el.perfReadout.textContent = "Audio error";
    setSessionState("Idle · audio error");
    showError("Audio could not be analysed", err.message);
    announceAlert(`Audio processing failed: ${err.message}`);
  } finally {
    state.busyFile = false;
    el.btnMic.disabled = false;
    el.audioFileInput.value = "";
    stopWaveLoop();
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
    hideError();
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
    const zeroGain = state.audioCtx.createGain();
    zeroGain.gain.value = 0;
    state.workletNode.connect(zeroGain);
    zeroGain.connect(state.audioCtx.destination);

    state.micActive = true;
    el.btnMic.classList.add("is-recording");
    el.micLabel.textContent = "Stop listening";
    setSessionState("Recording · 16 kHz mono", true);
    el.perfReadout.textContent = "Microphone active…";
    startWaveLoop();
    announce("Microphone capture started.");
  } catch (err) {
    await stopMic();
    showError("Microphone unavailable", err.message);
    announceAlert(`Microphone error: ${err.message}`);
    setSessionState("Idle · microphone error");
    el.perfReadout.textContent = "Microphone error";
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
  el.btnMic.classList.remove("is-recording");
  el.micLabel.textContent = "Start listening";
  stopWaveLoop();
  if (state.ready && state.audioLen > 0) {
    await runAvailableSteps(true);
    setSessionState("Session finished");
  }
  announce("Microphone stopped.");
}

/* ---------------- tabs ---------------- */

function selectTab(mode, focus = false) {
  const isTracker = mode === "tracker";
  el.tabTracker.setAttribute("aria-selected", String(isTracker));
  el.tabTutor.setAttribute("aria-selected", String(!isTracker));
  el.tabTracker.tabIndex = isTracker ? 0 : -1;
  el.tabTutor.tabIndex = isTracker ? -1 : 0;
  el.tabTracker.classList.toggle("active", isTracker);
  el.tabTutor.classList.toggle("active", !isTracker);
  el.panelTracker.hidden = !isTracker;
  el.panelTutor.hidden = isTracker;
  if (focus) (isTracker ? el.tabTracker : el.tabTutor).focus();
}

/* ---------------- export ---------------- */

function exportTranscript() {
  if (!state.wasm) return;
  const transcript = state.wasm.ctcTranscript();
  if (!transcript) return;
  const track = state.lastTrack || {};
  const report = state.lastReport;
  const lines = [
    "Quran ASR — offline session",
    `Generated: ${new Date().toLocaleString()}`,
    track.surah ? `Reference: ${track.surah}:${track.ayah} ${track.surah_name || ""}`.trim() : "Reference: unmatched",
    `Audio analysed: ${((state.stepIndex * STEP_SAMPLES) / SAMPLE_RATE).toFixed(1)} s`,
    report
      ? `Word accuracy: ${(report.word_accuracy * 100).toFixed(1)}% (${report.correct}/${report.num_words})`
      : "Word accuracy: no tutor pass",
    "",
    "Transcript:",
    transcript,
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `quran-asr-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.txt`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  announce("Transcript exported.");
}

/* ---------------- events ---------------- */

function toggleMic() {
  if (state.micActive) void stopMic();
  else void startMic();
}

function setupEvents() {
  el.btnLoadAssets.addEventListener("click", () => void initializeEngine());
  el.btnRetry.addEventListener("click", () => void initializeEngine());

  el.modelFileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const buf = await file.arrayBuffer();
    await initializeEngine(buf);
    el.modelFileInput.value = "";
  });

  el.tabTracker.addEventListener("click", () => selectTab("tracker"));
  el.tabTutor.addEventListener("click", () => selectTab("tutor"));
  for (const tab of [el.tabTracker, el.tabTutor]) {
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        selectTab(e.target === el.tabTracker ? "tutor" : "tracker", true);
      } else if (e.key === "Home") {
        e.preventDefault();
        selectTab("tracker", true);
      } else if (e.key === "End") {
        e.preventDefault();
        selectTab("tutor", true);
      }
    });
  }

  el.btnMic.addEventListener("click", toggleMic);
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

  el.btnExport.addEventListener("click", exportTranscript);

  el.reviewClear.addEventListener("click", () => renderReview(clearReview()));
  el.historyClear.addEventListener("click", () => renderHistory(clearHistory()));

  el.themeToggle.addEventListener("themechange", () => {
    state.accentColor = "";
    drawWave();
  });

  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.closest("input, select, textarea, [contenteditable='true']")) return;
    if (e.code === "Space") {
      if (el.btnMic.disabled || e.target.closest("button")) return;
      e.preventDefault();
      toggleMic();
    } else if (e.key === "r" || e.key === "R") {
      if (!el.btnReset.disabled) el.btnReset.click();
    } else if (e.key === "1") {
      selectTab("tracker");
    } else if (e.key === "2") {
      selectTab("tutor");
    }
  });

  window.addEventListener("resize", () => drawWave());
}

async function boot() {
  setStatusBadge(
    el.isolationBadge,
    self.crossOriginIsolated ? "WASM MT" : "WASM 1T",
    self.crossOriginIsolated ? "ok" : "warn"
  );

  if ("serviceWorker" in navigator) {
    try {
      await navigator.serviceWorker.register("./sw.js");
    } catch {
      // Service worker registration optional on non-HTTPS non-localhost origins
    }
  }

  setupTheme();
  setupEvents();
  clearWave();

  renderHistory(loadHistory());
  renderReview(loadReview());

  const cached = await hasCachedModelAndAssets();
  if (cached) {
    setStatusBadge(el.offlineBadge, "Cached · IndexedDB", "ok");
    void initializeEngine();
  } else {
    setStatusBadge(el.offlineBadge, "Not cached yet", "neutral");
    setSessionState("Idle · load the offline assets to begin");
  }
}

void boot();
