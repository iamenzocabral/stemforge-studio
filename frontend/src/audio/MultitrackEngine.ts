/** Low-latency Web Audio API multitrack engine (15+ synchronized tracks, lookahead scheduler, EQ, DJ filter, 60fps metering, soft limiter). */

import { getAudioStreamUrl } from '../services/api';
import type { BeatMarker, MixerChannelState, Track } from '../types/studio';
import {
  ENGINE_SAMPLE_RATE,
  LOOKAHEAD_SECONDS,
  MICRO_FADE_SECONDS,
  SCHEDULER_INTERVAL_MS,
  computeDjFilterParams,
  computeTrackAudibility,
  dbToLinearGain,
  planLookaheadClipSlices,
  planLookaheadMetronomeBeats,
} from './audioMath';

export interface MeterReading {
  rms: number; // 0..1 normalized
  peak: number; // 0..1 normalized
  clipping: boolean;
}

export interface EngineFrameTelemetry {
  playheadSeconds: number;
  isPlaying: boolean;
  trackMeters: Record<string, MeterReading>;
  masterMeter: MeterReading;
}

interface TrackChannelNodes {
  input: GainNode;
  eqLow: BiquadFilterNode;
  eqMid: BiquadFilterNode;
  eqHigh: BiquadFilterNode;
  djFilter: BiquadFilterNode;
  panner: StereoPannerNode;
  fader: GainNode;
  analyser: AnalyserNode;
  meterBuffer: Float32Array<ArrayBuffer>;
}

interface ActiveVoice {
  source: AudioBufferSourceNode;
  gain: GainNode;
}

function buildSoftLimiterCurve(): Float32Array<ArrayBuffer> {
  const samples = 4096;
  const curve = new Float32Array(new ArrayBuffer(samples * 4));
  for (let i = 0; i < samples; i += 1) {
    const x = (i * 2) / samples - 1;
    // Linear up to ~0.85, gentle tanh saturation approaching 0.99 to prevent harsh digital clipping
    curve[i] = Math.abs(x) < 0.82 ? x : Math.tanh(x * 1.15) * 0.985;
  }
  return curve;
}

export class MultitrackEngine {
  private ctx: AudioContext | null = null;
  private buffers = new Map<string, AudioBuffer>();
  private channels = new Map<string, TrackChannelNodes>();
  private activeVoices = new Set<ActiveVoice>();
  private scheduledKeys = new Set<string>();

  private masterInput: GainNode | null = null;
  private masterCompressor: DynamicsCompressorNode | null = null;
  private masterLimiter: WaveShaperNode | null = null;
  private masterGain: GainNode | null = null;
  private masterAnalyser: AnalyserNode | null = null;
  private masterMeterBuffer: Float32Array<ArrayBuffer> | null = null;

  private tracks: Track[] = [];
  private beats: BeatMarker[] = [];
  private durationSeconds = 0;

  private isPlaying = false;
  private anchorCtxTime = 0;
  private anchorSongTime = 0;
  private playheadSeconds = 0;
  private loopGeneration = 0;

  private loopEnabled = false;
  private loopStartSeconds = 0;
  private loopEndSeconds = 0;

  private metronomeEnabled = false;
  private metronomeVolume = 0.35;
  private globalSpeedRatio = 1.0;

  private schedulerTimer: number | null = null;
  private rafId: number | null = null;
  private peakHold = new Map<string, number>();
  private onTelemetry: ((telemetry: EngineFrameTelemetry) => void) | null = null;

  public setTelemetryListener(listener: ((telemetry: EngineFrameTelemetry) => void) | null): void {
    this.onTelemetry = listener;
  }

  public setGlobalSpeedRatio(ratio: number): void {
    const clamped = Math.max(0.5, Math.min(2.0, ratio));
    if (Math.abs(clamped - this.globalSpeedRatio) < 0.001) return;
    if (this.isPlaying && this.ctx) {
      // Preserve current playhead cleanly while smoothly re-anchoring playback clock
      const currentPos = this.getCurrentSongTime();
      this.globalSpeedRatio = clamped;
      void this.play(currentPos);
    } else {
      this.globalSpeedRatio = clamped;
    }
  }

  /** Load an offline cached pitch/speed/reverse WAV into memory for clip playback without stopping transport. */
  public async loadTransformedBuffer(cacheKey: string, streamUrl: string): Promise<void> {
    const bufKey = `transform:${cacheKey}`;
    if (this.buffers.has(bufKey)) return;
    const ctx = this.ensureContext();
    try {
      const res = await fetch(streamUrl);
      if (!res.ok) return;
      const arr = await res.arrayBuffer();
      const decoded = await ctx.decodeAudioData(arr.slice(0));
      this.buffers.set(bufKey, decoded);
    } catch {
      // ignore decode error
    }
  }

  /** Hot-reload a newly extracted or residual-updated track buffer without interrupting ongoing playback. */
  public async reloadTrackBuffer(projectId: string, trackId: string): Promise<void> {
    const ctx = this.ensureContext();
    try {
      const res = await fetch(`${getAudioStreamUrl(projectId, trackId)}&_t=${Date.now()}`);
      if (!res.ok) return;
      const arr = await res.arrayBuffer();
      const decoded = await ctx.decodeAudioData(arr.slice(0));
      this.buffers.set(trackId, decoded);
      this.ensureTrackChannel(trackId);
      this.syncMixerState(this.tracks);
    } catch {
      // ignore fetch error
    }
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx({ sampleRate: ENGINE_SAMPLE_RATE, latencyHint: 'interactive' });

      // Master bus with DynamicsCompressor + WaveShaper soft limiter
      this.masterInput = this.ctx.createGain();
      this.masterCompressor = this.ctx.createDynamicsCompressor();
      this.masterCompressor.threshold.value = -1.5;
      this.masterCompressor.knee.value = 6.0;
      this.masterCompressor.ratio.value = 12.0;
      this.masterCompressor.attack.value = 0.002;
      this.masterCompressor.release.value = 0.08;

      this.masterLimiter = this.ctx.createWaveShaper();
      this.masterLimiter.curve = buildSoftLimiterCurve();
      this.masterLimiter.oversample = '2x';

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1.0;

      this.masterAnalyser = this.ctx.createAnalyser();
      this.masterAnalyser.fftSize = 512;
      this.masterAnalyser.smoothingTimeConstant = 0.5;
      this.masterMeterBuffer = new Float32Array(new ArrayBuffer(this.masterAnalyser.fftSize * 4));

      this.masterInput.connect(this.masterCompressor);
      this.masterCompressor.connect(this.masterLimiter);
      this.masterLimiter.connect(this.masterGain);
      this.masterGain.connect(this.masterAnalyser);
      this.masterAnalyser.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  private ensureTrackChannel(trackId: string): TrackChannelNodes {
    const existing = this.channels.get(trackId);
    if (existing) return existing;

    const ctx = this.ensureContext();
    const input = ctx.createGain();
    const eqLow = ctx.createBiquadFilter();
    eqLow.type = 'lowshelf';
    eqLow.frequency.value = 100;

    const eqMid = ctx.createBiquadFilter();
    eqMid.type = 'peaking';
    eqMid.frequency.value = 1000;
    eqMid.Q.value = 1.0;

    const eqHigh = ctx.createBiquadFilter();
    eqHigh.type = 'highshelf';
    eqHigh.frequency.value = 8000;

    const djFilter = ctx.createBiquadFilter();
    djFilter.type = 'allpass';
    djFilter.frequency.value = 1000;

    const panner = ctx.createStereoPanner();
    const fader = ctx.createGain();

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.45;
    const meterBuffer = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));

    input.connect(eqLow);
    eqLow.connect(eqMid);
    eqMid.connect(eqHigh);
    eqHigh.connect(djFilter);
    djFilter.connect(panner);
    panner.connect(fader);
    fader.connect(analyser);
    if (this.masterInput) {
      analyser.connect(this.masterInput);
    }

    const nodes: TrackChannelNodes = {
      input,
      eqLow,
      eqMid,
      eqHigh,
      djFilter,
      panner,
      fader,
      analyser,
      meterBuffer,
    };
    this.channels.set(trackId, nodes);
    return nodes;
  }

  /** Load & decode 15+ tracks concurrently with bounded parallelism for instant multitrack playback. */
  public async loadProjectTracks(
    projectId: string,
    tracks: Track[],
    durationSeconds: number,
    onProgress?: (loaded: number, total: number) => void,
  ): Promise<void> {
    const ctx = this.ensureContext();
    this.tracks = tracks;
    this.durationSeconds = durationSeconds;

    const toFetch = tracks.filter((t) => Boolean(t.audio_path) && !this.buffers.has(t.id));
    let loadedCount = tracks.length - toFetch.length;
    onProgress?.(loadedCount, tracks.length);

    const concurrency = 6;
    let cursor = 0;

    const worker = async () => {
      while (cursor < toFetch.length) {
        const idx = cursor;
        cursor += 1;
        const trk = toFetch[idx];
        try {
          const res = await fetch(getAudioStreamUrl(projectId, trk.id));
          if (!res.ok) continue;
          const arrayBuf = await res.arrayBuffer();
          const audioBuf = await ctx.decodeAudioData(arrayBuf.slice(0));
          this.buffers.set(trk.id, audioBuf);
          this.ensureTrackChannel(trk.id);
        } catch {
          // Ignore individual decode failure so remaining stems still play cleanly
        } finally {
          loadedCount += 1;
          onProgress?.(loadedCount, tracks.length);
        }
      }
    };

    await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, toFetch.length)) }, worker));
    this.syncMixerState(tracks);
  }

  public updateSessionData(
    tracks: Track[],
    beats: BeatMarker[],
    masterMixer: MixerChannelState,
    durationSeconds: number,
  ): void {
    this.tracks = tracks;
    this.beats = beats;
    this.durationSeconds = durationSeconds;
    this.syncMixerState(tracks, masterMixer);
  }

  public syncMixerState(tracks: Track[], masterMixer?: MixerChannelState): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const audibility = computeTrackAudibility(tracks);

    for (const track of tracks) {
      const ch = this.channels.get(track.id);
      if (!ch) continue;

      const audible = audibility.get(track.id) ?? true;
      const targetGain = audible ? dbToLinearGain(track.mixer.volume_db) : 0.0;
      ch.fader.gain.setTargetAtTime(targetGain, now, 0.012);
      ch.panner.pan.setTargetAtTime(track.mixer.pan, now, 0.012);
      ch.eqLow.gain.setTargetAtTime(track.mixer.eq_low_db, now, 0.015);
      ch.eqMid.gain.setTargetAtTime(track.mixer.eq_mid_db, now, 0.015);
      ch.eqHigh.gain.setTargetAtTime(track.mixer.eq_high_db, now, 0.015);

      const dj = computeDjFilterParams(track.mixer.dj_filter ?? 0);
      if (ch.djFilter.type !== dj.type) {
        ch.djFilter.type = dj.type;
      }
      ch.djFilter.frequency.setTargetAtTime(dj.frequency, now, 0.015);
      ch.djFilter.Q.setTargetAtTime(dj.q, now, 0.015);
    }

    if (masterMixer && this.masterGain) {
      const masterTarget = masterMixer.mute ? 0.0 : dbToLinearGain(masterMixer.volume_db);
      this.masterGain.gain.setTargetAtTime(masterTarget, now, 0.012);
    }
  }

  public setLoopRegion(enabled: boolean, startSeconds: number, endSeconds: number): void {
    this.loopEnabled = enabled && endSeconds > startSeconds + 0.05;
    this.loopStartSeconds = Math.max(0, startSeconds);
    this.loopEndSeconds = Math.max(this.loopStartSeconds, endSeconds);
  }

  public setMetronome(enabled: boolean, volume = 0.35): void {
    this.metronomeEnabled = enabled;
    this.metronomeVolume = Math.max(0, Math.min(1, volume));
  }

  public async play(fromSeconds?: number): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    this.stopAllVoices(true);
    this.scheduledKeys.clear();
    this.loopGeneration += 1;

    const startPos = fromSeconds !== undefined ? Math.max(0, fromSeconds) : this.playheadSeconds;
    this.playheadSeconds = startPos;
    this.anchorSongTime = startPos;
    this.anchorCtxTime = ctx.currentTime + 0.015;
    this.isPlaying = true;

    this.scheduleTick();
    if (this.schedulerTimer !== null) {
      window.clearInterval(this.schedulerTimer);
    }
    this.schedulerTimer = window.setInterval(() => this.scheduleTick(), SCHEDULER_INTERVAL_MS);
    this.startMeterLoop();
  }

  public pause(): void {
    if (!this.isPlaying) return;
    this.playheadSeconds = this.getCurrentSongTime();
    this.isPlaying = false;
    this.stopScheduler();
    this.stopAllVoices(true);
    this.emitTelemetryFrame();
  }

  public stop(): void {
    this.isPlaying = false;
    this.playheadSeconds = this.loopEnabled ? this.loopStartSeconds : 0;
    this.stopScheduler();
    this.stopAllVoices(true);
    this.emitTelemetryFrame();
  }

  public seek(seconds: number): void {
    const clamped = Math.max(0, Math.min(this.durationSeconds || seconds, seconds));
    this.playheadSeconds = clamped;
    if (this.isPlaying) {
      void this.play(clamped);
    } else {
      this.emitTelemetryFrame();
    }
  }

  public getCurrentSongTime(): number {
    if (!this.isPlaying || !this.ctx) {
      return this.playheadSeconds;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.anchorCtxTime) * this.globalSpeedRatio;
    let pos = this.anchorSongTime + elapsed;

    if (this.loopEnabled && this.loopEndSeconds > this.loopStartSeconds) {
      const loopLen = this.loopEndSeconds - this.loopStartSeconds;
      if (pos >= this.loopEndSeconds) {
        const wraps = Math.floor((pos - this.loopStartSeconds) / loopLen);
        pos = this.loopStartSeconds + ((pos - this.loopStartSeconds) % loopLen);
        if (wraps > 0) {
          this.anchorSongTime = pos;
          this.anchorCtxTime = this.ctx.currentTime;
          this.loopGeneration += 1;
          this.scheduledKeys.clear();
        }
      }
    }
    return pos;
  }

  private scheduleTick(): void {
    if (!this.isPlaying || !this.ctx) return;
    const nowCtx = this.ctx.currentTime;
    const songNow = this.getCurrentSongTime();

    if (!this.loopEnabled && this.durationSeconds > 0 && songNow >= this.durationSeconds) {
      this.stop();
      return;
    }

    const windowStart = songNow;
    const songLookahead = LOOKAHEAD_SECONDS * this.globalSpeedRatio;
    let windowEnd = songNow + songLookahead;

    if (this.loopEnabled && this.loopEndSeconds > this.loopStartSeconds && windowEnd > this.loopEndSeconds) {
      const tailSongDuration = Math.max(0, this.loopEndSeconds - windowStart);
      const tailWallDuration = tailSongDuration / this.globalSpeedRatio;
      this.dispatchWindow(windowStart, this.loopEndSeconds, nowCtx, this.loopGeneration);
      const wrapSongDuration = songLookahead - tailSongDuration;
      if (wrapSongDuration > 0.002) {
        this.dispatchWindow(
          this.loopStartSeconds,
          this.loopStartSeconds + wrapSongDuration,
          nowCtx + tailWallDuration,
          this.loopGeneration + 1,
        );
      }
      return;
    }

    if (this.durationSeconds > 0) {
      windowEnd = Math.min(windowEnd, this.durationSeconds);
    }
    this.dispatchWindow(windowStart, windowEnd, nowCtx, this.loopGeneration);
  }

  private dispatchWindow(
    windowStartSec: number,
    windowEndSec: number,
    baseCtxTime: number,
    generation: number,
  ): void {
    if (!this.ctx || windowEndSec <= windowStartSec) return;

    const slices = planLookaheadClipSlices({
      tracks: this.tracks,
      windowStartSec,
      windowEndSec,
      sampleRate: ENGINE_SAMPLE_RATE,
      globalSpeedRatio: this.globalSpeedRatio,
      alreadyScheduledKeys: this.scheduledKeys,
      loopGeneration: generation,
    });

    for (const slice of slices) {
      const buffer = this.buffers.get(slice.bufferKey) ?? this.buffers.get(slice.trackId);
      if (!buffer) continue;
      const channel = this.ensureTrackChannel(slice.trackId);

      const safeOffset = Math.max(0, Math.min(buffer.duration - 0.002, slice.bufferOffsetSec));
      const maxPlayable = Math.max(0, buffer.duration - safeOffset);
      const sourceDuration = Math.min(slice.playDurationSec, maxPlayable);
      if (sourceDuration <= 0.002) continue;

      const startAt = Math.max(this.ctx.currentTime, baseCtxTime + slice.whenOffsetSec);
      const wallDuration = sourceDuration / slice.playbackRate;
      const endAt = startAt + wallDuration;

      const source = this.ctx.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.value = slice.playbackRate;

      const clipGain = this.ctx.createGain();
      const peakGain = slice.clipGain;

      const fadeIn = Math.min(slice.fadeInSec, wallDuration * 0.45);
      const fadeOut = Math.min(slice.fadeOutSec, wallDuration * 0.45);
      clipGain.gain.setValueAtTime(0.0001, startAt);
      clipGain.gain.linearRampToValueAtTime(peakGain, startAt + fadeIn);
      if (endAt - fadeOut > startAt + fadeIn) {
        clipGain.gain.setValueAtTime(peakGain, endAt - fadeOut);
      }
      clipGain.gain.linearRampToValueAtTime(0.0001, endAt);

      source.connect(clipGain);
      clipGain.connect(channel.input);

      const voice: ActiveVoice = { source, gain: clipGain };
      this.activeVoices.add(voice);
      this.scheduledKeys.add(slice.scheduleKey);

      source.onended = () => {
        this.activeVoices.delete(voice);
        source.disconnect();
        clipGain.disconnect();
      };
      source.start(startAt, safeOffset, sourceDuration);
    }

    if (this.metronomeEnabled && this.beats.length > 0 && this.masterInput) {
      const ticks = planLookaheadMetronomeBeats({
        beats: this.beats,
        windowStartSec,
        windowEndSec,
        globalSpeedRatio: this.globalSpeedRatio,
        alreadyScheduledKeys: this.scheduledKeys,
        loopGeneration: generation,
      });

      for (const tick of ticks) {
        const startAt = Math.max(this.ctx.currentTime, baseCtxTime + tick.whenOffsetSec);
        const osc = this.ctx.createOscillator();
        const env = this.ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(tick.frequencyHz, startAt);
        const level = tick.isDownbeat ? this.metronomeVolume : this.metronomeVolume * 0.65;
        env.gain.setValueAtTime(0.0001, startAt);
        env.gain.linearRampToValueAtTime(level, startAt + 0.002);
        env.gain.exponentialRampToValueAtTime(0.0001, startAt + 0.032);
        osc.connect(env);
        env.connect(this.masterInput);
        osc.start(startAt);
        osc.stop(startAt + 0.036);
        this.scheduledKeys.add(tick.scheduleKey);
      }
    }
  }

  private stopAllVoices(withMicroFade: boolean): void {
    const now = this.ctx?.currentTime ?? 0;
    for (const voice of this.activeVoices) {
      try {
        if (withMicroFade && this.ctx) {
          voice.gain.gain.cancelScheduledValues(now);
          voice.gain.gain.setValueAtTime(voice.gain.gain.value, now);
          voice.gain.gain.linearRampToValueAtTime(0.0001, now + MICRO_FADE_SECONDS);
          voice.source.stop(now + MICRO_FADE_SECONDS + 0.002);
        } else {
          voice.source.stop();
        }
      } catch {
        // Voice may already be ended
      }
    }
    this.activeVoices.clear();
  }

  private stopScheduler(): void {
    if (this.schedulerTimer !== null) {
      window.clearInterval(this.schedulerTimer);
      this.schedulerTimer = null;
    }
  }

  private startMeterLoop(): void {
    if (this.rafId !== null) return;
    const step = () => {
      this.emitTelemetryFrame();
      if (this.isPlaying) {
        this.rafId = window.requestAnimationFrame(step);
      } else {
        this.rafId = null;
      }
    };
    this.rafId = window.requestAnimationFrame(step);
  }

  private measureAnalyser(analyser: AnalyserNode, buf: Float32Array<ArrayBuffer>, id: string): MeterReading {
    if (!this.isPlaying) {
      const prev = this.peakHold.get(id) ?? 0;
      const decayed = Math.max(0, prev * 0.82);
      this.peakHold.set(id, decayed);
      return { rms: 0, peak: decayed, clipping: false };
    }
    analyser.getFloatTimeDomainData(buf);
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < buf.length; i += 1) {
      const a = Math.abs(buf[i]);
      sumSq += a * a;
      if (a > peak) peak = a;
    }
    const rms = Math.sqrt(sumSq / buf.length);
    const prevPeak = this.peakHold.get(id) ?? 0;
    const heldPeak = peak >= prevPeak ? peak : prevPeak * 0.94;
    this.peakHold.set(id, heldPeak);
    return {
      rms: Math.min(1, rms * 1.6),
      peak: Math.min(1, heldPeak),
      clipping: peak >= 0.985,
    };
  }

  private emitTelemetryFrame(): void {
    if (!this.onTelemetry) return;
    const trackMeters: Record<string, MeterReading> = {};
    for (const [id, ch] of this.channels.entries()) {
      trackMeters[id] = this.measureAnalyser(ch.analyser, ch.meterBuffer, id);
    }
    const masterMeter: MeterReading =
      this.masterAnalyser && this.masterMeterBuffer
        ? this.measureAnalyser(this.masterAnalyser, this.masterMeterBuffer, '__master__')
        : { rms: 0, peak: 0, clipping: false };

    this.onTelemetry({
      playheadSeconds: this.getCurrentSongTime(),
      isPlaying: this.isPlaying,
      trackMeters,
      masterMeter,
    });
  }

  public dispose(): void {
    this.stop();
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.buffers.clear();
    this.channels.clear();
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
