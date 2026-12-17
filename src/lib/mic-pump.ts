/**
 * Captures microphone PCM from a live MediaStream, resamples it to
 * 16 kHz 16-bit mono (the format Azure Speech expects by default), and hands
 * chunks to a writer once one is attached.
 *
 * Chunks produced before a writer is attached are buffered, so nothing spoken
 * between the mic opening and the recognizer starting (token fetch, SDK load,
 * WebSocket handshake) is lost — this is what keeps the first words of an
 * assessment recording from being dropped from the recognized text.
 *
 * Also computes a smoothed 0..1 mic level for the recording UI.
 */

const TARGET_SAMPLE_RATE = 16000;
const BUFFER_SIZE = 4096;

export interface MicPumpOptions {
  onLevel?: (level: number) => void;
}

export class MicPump {
  private ctx: AudioContext;
  private source: MediaStreamAudioSourceNode;
  private processor: ScriptProcessorNode;
  private sink: GainNode;
  private writer: ((data: ArrayBuffer) => void) | null = null;
  private pending: ArrayBuffer[] = [];
  private level = 0;
  /** Fractional position (in input samples) of the next 16 kHz output sample. */
  private readIndex = 0;
  /** Total input samples consumed so far. */
  private consumed = 0;
  private stopped = false;

  constructor(stream: MediaStream, options: MicPumpOptions = {}) {
    this.ctx = new AudioContext();
    void this.ctx.resume().catch(() => {});
    this.source = this.ctx.createMediaStreamSource(stream);

    // ScriptProcessorNode is deprecated but still the simplest way to tap raw
    // PCM without loading a separate AudioWorklet module.
    this.processor = this.ctx.createScriptProcessor(BUFFER_SIZE, 1, 1);
    // onaudioprocess only fires while the node pulls data, so route it through
    // a muted gain to the destination — no audible mic echo.
    this.sink = this.ctx.createGain();
    this.sink.gain.value = 0;

    this.processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);

      // Same smoothing formula as the previous analyser-based volume meter.
      let sum = 0;
      for (let i = 0; i < input.length; i++) {
        sum += input[i] * input[i];
      }
      const rms = Math.sqrt(sum / input.length);
      this.level = this.level * 0.6 + Math.min(1, rms * 4) * 0.4;
      options.onLevel?.(this.level);

      const chunk = this.toTargetFormat(input);
      if (!chunk) return;
      if (this.writer) {
        this.writer(chunk);
      } else {
        this.pending.push(chunk);
      }
    };

    this.source.connect(this.processor);
    this.processor.connect(this.sink);
    this.sink.connect(this.ctx.destination);
  }

  /** Smoothed 0..1 mic level for UI meters. */
  get micLevel(): number {
    return this.level;
  }

  /** Start handing resampled chunks to `write`; flushes anything buffered first. */
  attachWriter(write: (data: ArrayBuffer) => void): void {
    this.writer = write;
    for (const chunk of this.pending.splice(0)) {
      write(chunk);
    }
  }

  /** Stop forwarding live chunks (buffered-but-unattached chunks are dropped). */
  detachWriter(): void {
    this.writer = null;
  }

  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    this.detachWriter();
    this.processor.onaudioprocess = null;
    for (const node of [this.source, this.processor, this.sink]) {
      try {
        node.disconnect();
      } catch {
        /* already disconnected */
      }
    }
    void this.ctx.close().catch(() => {});
  }

  /**
   * Linear-interpolation resample from the AudioContext's sample rate
   * (typically 44.1 or 48 kHz) to 16 kHz mono, converting Float32 → Int16.
   * Positions are tracked across chunks so the output stream is continuous.
   */
  private toTargetFormat(input: Float32Array): ArrayBuffer | null {
    const ratio = this.ctx.sampleRate / TARGET_SAMPLE_RATE;
    const end = this.consumed + input.length;
    const out = new Int16Array(Math.ceil(input.length / ratio) + 1);
    let n = 0;
    while (this.readIndex + 1 < end) {
      if (this.readIndex < this.consumed) {
        // First output position of a chunk can fall just before its window;
        // skip ahead to the next valid (interpolatable) pair of samples.
        this.readIndex += ratio;
        continue;
      }
      const local = this.readIndex - this.consumed;
      const i0 = Math.floor(local);
      const s0 = input[i0];
      const s1 = input[i0 + 1];
      const sample = s0 + (s1 - s0) * (local - i0);
      out[n++] = (Math.max(-1, Math.min(1, sample)) * 32767) | 0;
      this.readIndex += ratio;
    }
    this.consumed = end;
    if (n === 0) return null;
    return out.subarray(0, n).slice().buffer;
  }
}
