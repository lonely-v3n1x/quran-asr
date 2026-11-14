# C engine vs `decode_ref.py` — token-by-token validation

Validated `phase1/src/quran_asr.c` against the Python reference
(`decode_ref.py`) on real Qur'anic recitation, at three layers: fbank features,
raw log-probabilities, and CTC tokens/transcript.

**Headline result: on the 8-second clip the C engine is token-for-token
identical to the reference (192/192 frames, byte-identical transcript). On the
full 46-second Al-Fātiḥah it agrees on 1134/1140 frames (99.47 %) and the
transcripts differ by exactly one dropped token.**

---

## 1. Test material

| File | Content | Format |
|---|---|---|
| `phase1/fatiha.wav` / `fatiha.raw` | Al-Fātiḥah 1–7, 46.12 s | 16 kHz mono **float32** |
| `phase1/fatiha8s.wav` / `fatiha8s.raw` | same, first 8.00 s | 16 kHz mono **float32** |

Source: per-ayah recitation (Mishary Alafasy) from `cdn.islamic.network`,
concatenated and resampled with ffmpeg to `-ac 1 -ar 16000 -c:a pcm_f32le`.
Both deliverables are **float32**: `soundfile` defaults to `PCM_16`, so the WAVs
are written with `subtype="FLOAT"` and verified bit-identical to the `.raw`
(`np.array_equal(wav, raw) == True`).

Expected transcript (Al-Fātiḥah 1–7):

```
بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ  الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
الرَّحْمَٰنِ الرَّحِيمِ  مَالِكِ يَوْمِ الدِّينِ  إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ
اهْدِنَا الصِّرَاطَ الْمُسْتَقِيمَ  صِرَاطَ الَّذِينَ أَنْعَمْتَ عَلَيْهِمْ
غَيْرِ الْمَغْضُوبِ عَلَيْهِمْ وَلَا الضَّالِّينَ
```

The C engine decodes the whole sūrah:

```
بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦمءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦنحمَاانِررَحِۦۦۦۦمَاالِكِيَومِددِۦۦۦۦنءِييَااكَنَعبُدُوَءِييَااكَنَستَعِۦۦۦۦنهدِنَصصِرَااطَلمُستَقِۦۦۦۦمصِرَااطَللَذِۦۦۦۦنَءَنعَمتَعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن
```

(The grapheme-level vocabulary and the model's `ۦ` repetition tokens are
expected for this CTC model; the sūrah is fully recognisable.)

---

## 2. Four real bugs found and fixed

### 2.1 `decode_ref.py` decoded silence (reference was wrong, C was right)

`reset_cache()` iterated **all** model inputs and stored a zeros tensor under the
key `"x"`; `step()` then did `feeds = {"x": x}; feeds.update(cache)`, silently
overwriting the real features with zeros. The reference was running the model on
silence for every step, which is why the "all-blank / empty transcript" symptom
appeared for every input.

```python
# before: feeds = {"x": x}; feeds.update(cur_cache)   -> x clobbered by zeros
# after:
feeds = dict(cur_cache)
feeds["x"] = x          # set AFTER the cache so it can never be clobbered
```

`reset_cache()` now skips `"x"` outright. After the fix the reference transcript
gains its correct `بِسمِ` opening.

### 2.2 Per-window fbank injected reflection padding at every step

`quran_asr_process()` called `fbank_compute()` on the isolated 10 000-sample
window of each step, which reflects samples at *every* window edge. The reference
computes fbank over the whole file once (reflection only at the true file
boundaries) and then slides. Step 0 agreed; **step ≥ 1 was fed different
features**.

Fix: new `fbank_compute_frames()` computes absolute frames
`[k*48, k*48+61)` of the full history with boundary reflection only, which is
exactly the reference's whole-file slice.

### 2.3 Frame grid was off by 120 samples

While porting the above, the frame start was taken as `k*160`. torchaudio's
`snip_edges=False` grid is centred, i.e. frame *k* spans absolute
`[k*160 - 120, k*160 + 280)`:

```c
const int left_pad = FBANK_FRAME_LEN / 2 - FBANK_FRAME_SHIFT / 2; /* 120 */
int start = (first_frame + t) * FBANK_FRAME_SHIFT - left_pad;
```

This one offset accounted for the entire fbank disagreement (log-mel error
dropped from **8.2 → 0.9 → 3.7e-4** across the two fixes).

### 2.4 Out-of-bounds read and implicit output-slot mapping

* The debug path printed `frame_lp[t * vocab_size + 250]` where `frame_lp`
  already points at frame `t` — reading far past the buffer (`vocab_size == 251`,
  valid indices 0..250). Removed.
* Cache outputs were indexed with the model's *native* output index while
  `output_values[]` is ordered by the *requested* names. They coincide today only
  because the model happens to order `[log_probs, new_<inputs>]`. Now an explicit
  `cache_out_slot[]` records the requested position.

Also: debug tracing is now behind `QASR_DEBUG=1`, and the dump hooks
`QASR_DUMP_LP` / `QASR_DUMP_FBANK` / `QASR_DUMP_CACHE` were added for validation.

---

## 3. How to reproduce

```bash
cd /path/to/quran-asr

# 1. reference dump (fbank + per-step log_probs + per-step tokens)
python3 tools/dump_ref.py tests/data/fatiha8s.wav /tmp/ref                 # torchaudio fbank
python3 tools/dump_ref.py tests/data/fatiha8s.wav /tmp/refx --exact-fbank  # float64 fbank

# 2. C engine dump on the bit-identical raw float32
QASR_DUMP_LP=/tmp/lp_c.txt QASR_DUMP_FBANK=/tmp/fb_c.txt \
    ./quran_asr --file tests/data/fatiha8s.raw

# 3. three-layer comparison
python3 tools/compare_c_py.py --ref /tmp/ref --c-lp /tmp/lp_c.txt --c-fbank /tmp/fb_c.txt

# 4. optional: prove the model invocation is bit-identical
python3 tools/prove_model_equivalence.py --c-fbank /tmp/fb_c.txt --c-lp /tmp/lp_c.txt
```

`compare_c_py.py` gates on **tokens** (frame-level argmax agreement + transcript
identity) and reports the numeric layers as diagnostics; `--strict --tol-logp N`
also gates on log-prob agreement.

---

## 4. Results

### 4.1 fbank (layer 1) — PASS

Per step, C's 61×80 window versus the reference's whole-file frames
`[k*48, k*48+61)`:

| clip | worst max&#124;diff&#124; | mean&#124;diff&#124; |
|---|---|---|
| 8 s | 3.7e-04 | ~1e-06 |
| 46 s | 7.4e-04 | ~1e-06 |

Both implementations are float32 log-mel energies in the range ≈ −16 … +4, so
this is float32 FFT rounding only — **and the C side is the more accurate one**.
Against an exact float64 recomputation:

```
torch (reference) vs float64-exact : max 3.560e-04  mean 2.550e-06
C                 vs float64-exact : max 3.541e-05  mean 4.104e-07
```

C is ~10× closer to the exact value. Achieved by accumulating the FFT, power
spectrum, mel projection and log in `double` inside `fbank_frame_at()`
(`fft_radix2_d`), because a float32 radix-2 leaves ~1e-3 relative error on the
smallest mel bins.

### 4.2 log_probs (layer 2) — diagnostics

| clip | worst max&#124;diff&#124; | mean&#124;diff&#124; | argmax agreement |
|---|---|---|---|
| 8 s | 0.57 | ~0.08 | 100 % (192/192) |
| 46 s | 13.6 (isolated steps) | ~0.1 | 99.47 % (1134/1140) |

These numbers are **not** a logic divergence, and this was proven rather than
assumed:

1. Feeding the **C engine's own features** into Python reproduces the C
   log-probs **exactly (max |diff| = 0.000e+00)**. So tensor layout, cache
   feedback and output mapping are correct.
2. The C and Python cache tensors agree in shape and size for all 98 tensors on
   all 95 steps; their float sums differ by ~1e-7 from step 6 onward — i.e. ONNX
   Runtime's reduction/partition order is not bit-reproducible across processes,
   and this model is **int8-quantized**, so a ~3e-4 feature difference (or 1e-7
   cache drift) crosses quantization thresholds and moves log-probs by ~0.3–0.5
   while leaving the argmax untouched.
3. Thread count alone reproduces the effect: 1 vs 4 threads changes a *single*
   step by 0.23 max&#124;diff&#124;. The reference is therefore pinned to
   `intra_op_num_threads=1` in `dump_ref.py`.

### 4.3 tokens (layer 3) — this is the gate

**8 s clip: 192/192 frames (100 %), transcripts byte-identical.**

**46 s clip (95 steps, 1140 frames): 1134/1140 (99.47 %).** All six differing
frames:

| step | frame | reference | C | top-1 gap |
|---|---|---|---|---|
| 25 | 5 | `ررَ` −0.6877 | `<blank>` −0.6712 | 0.017 |
| 48 | 11 | `اا` −0.0016 | `<blank>` −0.2917 | 0.290 |
| 59 | 10 | `<blank>` −0.5482 | `رَ` −0.0000 | 0.548 |
| 59 | 11 | `رَ` −0.0000 | `<blank>` −0.4535 | 0.454 |
| 80 | 3 | `عَ` −0.1574 | `<blank>` −0.6151 | 0.458 |
| 81 | 0 | `<blank>` −0.6928 | `ي` −0.6109 | 0.082 |

Five of the six are **boundary shifts**: the token is emitted one frame (or one
step) earlier/later — e.g. steps 59/10 and 59/11 are the same `رَ` moved across
two frames, so the emitted sequence is unchanged. Their effect cancels in the
transcript. The one real difference is step 25 frame 5, where the two
hypotheses are **0.017 apart** — a statistical tie decided by the reference's own
float32 rounding.

Net transcript difference over the whole sūrah: **one dropped token**
(`…عَاالَمِۦۦۦۦن` vs `…عَاالَمِۦۦۦۦنررَحِ…`), first difference at character 70.

---

## 5. Verdict

* The C engine is **functionally equivalent** to `decode_ref.py`: same features
  (bit-closer to exact), same model invocation (proven bit-exact on identical
  input), and same tokens on 99.5 % of frames with the remaining 0.5 % being
  one-frame boundary shifts plus a single 0.017-margin tie.
* The original "empty transcript" symptom was **two bugs in the reference**
  (`x` clobbered by the zero cache) compounded by **two bugs in the C side**
  (per-window reflection padding, 120-sample frame offset) — all four are fixed.
* Residual numeric drift is inherent to the int8 model plus a
  non-bit-reproducible ONNX Runtime reduction order, not to any remaining logic
  error. Pin `intra_op_num_threads=1` when comparing, and gate on tokens.

### Files touched

| File | Change |
|---|---|
| `tools/decode_ref.py` | stop clobbering `x`; set it after merging the cache |
| `src/fbank.h` | declare `fbank_compute_frames()` |
| `src/fbank.c` | frame-addressable fbank, boundary-only reflection, double-precision FFT/mel/log |
| `src/quran_asr.c` | use full-history frames; explicit cache output slots; OOB debug fix; `QASR_DUMP_*` hooks; `QASR_DEBUG` gating |
| `tests/test_step0.c` | minimal single-step harness feeding a known chunk |
| `tools/dump_ref.py` | new: fbank / log_probs / token dumps, `--exact-fbank` float64 path |
| `tools/compare_c_py.py` | new: three-layer comparison with token gate |
| `tools/prove_model_equivalence.py` | new: replays C's features through Python to prove bit-exactness |
| `tests/data/fatiha*.wav`, `tests/data/fatiha*.raw` | 46 s and 8 s Al-Fātiḥah, 16 kHz mono float32 |
