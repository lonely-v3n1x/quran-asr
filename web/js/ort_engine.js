import * as ort from "../vendor/ort.wasm.min.mjs";

export const SAMPLE_RATE = 16000;
export const CHUNK_FRAMES = 61;
export const STEP_FRAMES = 48;
export const STEP_SAMPLES = 7680;
export const WINDOW_SAMPLES = 10000;
export const NUM_MELS = 80;
export const VOCAB_SIZE = 251;

function resolveDims(meta, name) {
  const raw = meta?.shape ?? meta?.dimensions ?? null;
  if (Array.isArray(raw) && raw.length > 0) {
    return raw.map((d) => (typeof d === "number" && d > 0 ? d : 1));
  }
  if (name === "embed_states") return [1, 128, 3, 19];
  if (name === "processed_lens") return [1];
  return null;
}

function resolveType(meta, name) {
  if (typeof meta?.type === "string") return meta.type;
  if (name === "processed_lens") return "int64";
  return "float32";
}

function makeZeroTensor(type, dims) {
  const count = dims.reduce((acc, d) => acc * d, 1);
  if (type === "int64") {
    return new ort.Tensor("int64", new BigInt64Array(count), dims);
  }
  return new ort.Tensor("float32", new Float32Array(count), dims);
}

export class OrtStreamingEngine {
  constructor(session) {
    this.session = session;
    this.states = new Map();
    this.resetStates();
  }

  static async create(modelBuffer) {
    ort.env.wasm.wasmPaths = "./vendor/";
    ort.env.wasm.numThreads = self.crossOriginIsolated ? 2 : 1;
    ort.env.wasm.simd = true;

    const bytes = modelBuffer instanceof Uint8Array ? modelBuffer : new Uint8Array(modelBuffer);
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return new OrtStreamingEngine(session);
  }

  resetStates() {
    this.states.clear();
    const metaList = this.session.inputMetadata;
    const names = this.session.inputNames;

    for (let i = 0; i < names.length; i++) {
      const name = names[i];
      if (name === "x") continue;
      let meta = null;
      if (Array.isArray(metaList)) {
        meta = metaList[i] ?? null;
      } else if (metaList && typeof metaList === "object") {
        meta = metaList[name] ?? null;
      }
      const dims = resolveDims(meta, name);
      if (!dims) {
        throw new Error(`Unable to resolve ONNX tensor shape for cache input "${name}"`);
      }
      const type = resolveType(meta, name);
      this.states.set(name, makeZeroTensor(type, dims));
    }
  }

  async runStep(fbank61x80) {
    const xTensor = new ort.Tensor("float32", fbank61x80, [1, CHUNK_FRAMES, NUM_MELS]);
    const feeds = { x: xTensor };
    for (const [name, tensor] of this.states.entries()) {
      feeds[name] = tensor;
    }

    const outputs = await this.session.run(feeds);
    for (const name of this.states.keys()) {
      const nextTensor = outputs[`new_${name}`];
      if (nextTensor) {
        this.states.set(name, nextTensor);
      }
    }

    const logProbs = outputs.log_probs;
    if (!logProbs) {
      throw new Error('Model outputs missing "log_probs"');
    }
    const numFrames = logProbs.dims.length >= 2 ? logProbs.dims[1] : 1;
    const vocabSize = logProbs.dims.length >= 3 ? logProbs.dims[2] : VOCAB_SIZE;
    return {
      data: logProbs.data,
      numFrames,
      vocabSize,
    };
  }
}
