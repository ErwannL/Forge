import { releaseSoundFocus, takeSoundFocus } from './soundFocus';

let sharedContext: AudioContext | null = null;
let sleepTimer: ReturnType<typeof setTimeout> | undefined;

/** Browsers limit the number of audio contexts, so the whole page uses one. */
export function audioContext(): AudioContext {
  sharedContext ??= new AudioContext({ latencyHint: 'interactive' });
  return sharedContext;
}

/** Short fades hide the click of a waveform cut in the middle. */
const FADE_SECONDS = 0.008;

/**
 * Plays one decoded buffer. Looping is done by the audio thread itself (AudioBufferSourceNode),
 * so the end joins the start on the exact sample, without any gap.
 */
export class ClipPlayer {
  readonly analyser: AnalyserNode;
  private readonly volumeNode: GainNode;
  private source: AudioBufferSourceNode | null = null;
  private fade: GainNode | null = null;
  private startedAt = 0;
  private offset = 0;
  private looping = false;

  constructor(
    private readonly context: AudioContext,
    readonly buffer: AudioBuffer,
    private readonly onChange: () => void,
  ) {
    this.analyser = context.createAnalyser();
    this.analyser.fftSize = 2048;
    this.analyser.minDecibels = -88;
    this.analyser.maxDecibels = -18;
    this.analyser.smoothingTimeConstant = 0.78;
    this.volumeNode = context.createGain();
    this.analyser.connect(this.volumeNode).connect(context.destination);
  }

  get playing(): boolean {
    return this.source !== null;
  }

  get position(): number {
    if (!this.source) return this.offset;
    const time = this.offset + Math.max(0, this.context.currentTime - this.startedAt);
    const { duration } = this.buffer;
    return this.looping ? time % duration : Math.min(time, duration);
  }

  play(): void {
    if (this.source) return;
    takeSoundFocus(this);
    clearTimeout(sleepTimer);
    // The context starts suspended until a user gesture; its clock waits with it.
    void this.context.resume();
    if (this.offset >= this.buffer.duration) this.offset = 0;
    const source = this.context.createBufferSource();
    const fade = this.context.createGain();
    source.buffer = this.buffer;
    source.loop = this.looping;
    source.connect(fade).connect(this.analyser);
    this.startedAt = this.context.currentTime;
    if (this.offset > 0) {
      fade.gain.setValueAtTime(0, this.startedAt);
      fade.gain.linearRampToValueAtTime(1, this.startedAt + FADE_SECONDS);
    }
    source.onended = () => {
      if (this.source !== source) return;
      this.source = null;
      this.fade = null;
      this.offset = 0;
      this.rest();
    };
    source.start(0, this.offset);
    this.source = source;
    this.fade = fade;
    this.onChange();
  }

  pause(): void {
    if (!this.source) return;
    this.offset = this.position;
    this.stopSource();
    this.rest();
  }

  seek(seconds: number): void {
    const target = Math.min(Math.max(0, seconds), this.buffer.duration);
    const wasPlaying = this.playing;
    if (wasPlaying) this.stopSource();
    this.offset = target;
    if (wasPlaying && target < this.buffer.duration) this.play();
    else if (wasPlaying) this.rest();
    this.onChange();
  }

  setLoop(loop: boolean): void {
    if (this.source) {
      this.offset = this.position;
      this.startedAt = this.context.currentTime;
      this.source.loop = loop;
    }
    this.looping = loop;
  }

  setVolume(volume: number): void {
    // Squared, so that the slider follows how loudness is heard.
    this.volumeNode.gain.setTargetAtTime(volume ** 2, this.context.currentTime, 0.01);
  }

  dispose(): void {
    if (this.source) this.stopSource();
    this.rest(false);
    this.analyser.disconnect();
    this.volumeNode.disconnect();
  }

  private stopSource(): void {
    const { source, fade } = this;
    this.source = null;
    this.fade = null;
    if (!source || !fade) return;
    const now = this.context.currentTime;
    fade.gain.cancelScheduledValues(now);
    fade.gain.setValueAtTime(fade.gain.value, now);
    fade.gain.linearRampToValueAtTime(0, now + FADE_SECONDS);
    source.stop(now + FADE_SECONDS);
  }

  /** Gives the sound focus back and lets the audio hardware sleep. */
  private rest(notify = true): void {
    releaseSoundFocus(this);
    clearTimeout(sleepTimer);
    sleepTimer = setTimeout(() => void this.context.suspend(), 1500);
    if (notify) this.onChange();
  }
}
