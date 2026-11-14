# Model files

`tokens.txt` (251 graphemes + ḥarakāt) is committed.

The int8 model is **not** committed because of its size:

| File | Size | Role |
|---|---|---|
| `zipformer_p_arabic_v3.1.int8.onnx` | 73 MB | streaming CTC, 251 tokens, 61-frame windows |
| `model.int8.onnx` | 36 MB | optional non-streaming letter verifier (31 tokens) |

Fetch them with:

```bash
../scripts/fetch_models.sh /path/to/zipformer_p_arabic_v3.1.int8.onnx /path/to/tokens.txt
# or
MODEL_URL=https://… ../scripts/fetch_models.sh
```

Path resolution at runtime: `--model`/`--tokens` → `QURAN_ASR_MODEL`/
`QURAN_ASR_TOKENS` → `./models/` → `~/Downloads/`.