class Downsample16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.phase = 0;
    this.outBuffer = new Float32Array(1600);
    this.outLen = 0;
    this.lastSample = 0;
    this.hasLast = false;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || input[0].length === 0) {
      return true;
    }
    const ch = input[0];
    if (sampleRate === this.targetRate) {
      for (let i = 0; i < ch.length; i++) {
        this.outBuffer[this.outLen++] = ch[i];
        if (this.outLen === this.outBuffer.length) {
          this.port.postMessage(this.outBuffer.buffer, [this.outBuffer.buffer]);
          this.outBuffer = new Float32Array(1600);
          this.outLen = 0;
        }
      }
      return true;
    }

    const ratio = sampleRate / this.targetRate;
    let pos = this.phase;

    while (pos < ch.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      let s0;
      let s1;
      if (idx < 0) {
        s0 = this.hasLast ? this.lastSample : ch[0];
        s1 = ch[0];
      } else {
        s0 = ch[idx];
        s1 = idx + 1 < ch.length ? ch[idx + 1] : ch[idx];
      }
      this.outBuffer[this.outLen++] = s0 + frac * (s1 - s0);
      if (this.outLen === this.outBuffer.length) {
        this.port.postMessage(this.outBuffer.buffer, [this.outBuffer.buffer]);
        this.outBuffer = new Float32Array(1600);
        this.outLen = 0;
      }
      pos += ratio;
    }

    this.phase = pos - ch.length;
    this.lastSample = ch[ch.length - 1];
    this.hasLast = true;
    return true;
  }
}

registerProcessor("downsample-16k-processor", Downsample16kProcessor);
