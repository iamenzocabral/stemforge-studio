/** Pure audio DSP, mixer curve, Mute/Solo, DJ filter, and predictive lookahead scheduling math. */

import type { BeatMarker, TimelineClip, Track } from '../types/studio';

export const ENGINE_SAMPLE_RATE = 44100;
export const MICRO_FADE_SECONDS = 0.005; // 5 ms anti-click micro-fade
export const LOOKAHEAD_SECONDS = 0.12; // 120 ms predictive lookahead window
export const SCHEDULER_INTERVAL_MS = 25; // 25 ms scheduler tick

export interface DjFilterConfig {
  type: BiquadFilterType;
  frequency: number;
  q: number;
  active: boolean;
}

export interface ScheduledClipSlice {
  trackId: string;
  clipId: string;
  /** AudioContext timestamp (or timeline-relative offset from window start) when slice begins */
  whenOffsetSec: number;
  /** Source AudioBuffer offset in seconds */
  bufferOffsetSec: number;
  /** Duration of source buffer to play in seconds */
  playDurationSec: number;
  /** Playback rate (time stretch ratio) */
  playbackRate: number;
  /** Linear gain from clip gain_db */
  clipGain: number;
  /** Fade-in duration in seconds applied from slice start (including micro-fade) */
  fadeInSec: number;
  /** Fade-out duration in seconds applied before slice end (including micro-fade) */
  fadeOutSec: number;
  /** Unique scheduling key to prevent duplicate dispatch inside overlapping lookahead ticks */
  scheduleKey: string;
}

export interface ScheduledMetronomeTick {
  beatIndex: number;
  whenOffsetSec: number;
  isDownbeat: boolean;
  frequencyHz: number;
  scheduleKey: string;
}

/** Convert decibels [-60 .. +6] to linear amplitude with true silence floor at -60 dB. */
export function dbToLinearGain(db: number): number {
  if (!Number.isFinite(db) || db <= -60.0) {
    return 0.0;
  }
  const clamped = Math.min(12.0, Math.max(-60.0, db));
  return Math.pow(10, clamped / 20.0);
}

/** Map linear fader travel [0..1] to a natural pro-audio dB curve (-60 dB .. +6 dB, unity ~0.75). */
export function faderPositionToDb(position: number): number {
  const p = Math.max(0, Math.min(1, position));
  if (p <= 0.001) return -60.0;
  // Smooth curve: 0 -> -60 dB, 0.75 -> 0 dB, 1.0 -> +6 dB
  if (p >= 0.75) {
    return Number((((p - 0.75) / 0.25) * 6.0).toFixed(2));
  }
  const norm = p / 0.75; // 0..1
  const db = -60.0 * Math.pow(1.0 - norm, 2.2);
  return Number(db.toFixed(2));
}

/** Inverse mapping from dB [-60..+6] back to fader travel [0..1]. */
export function dbToFaderPosition(db: number): number {
  if (db <= -60.0) return 0;
  if (db >= 6.0) return 1;
  if (db >= 0.0) {
    return 0.75 + (db / 6.0) * 0.25;
  }
  const ratio = Math.min(1, Math.max(0, -db / 60.0));
  return 0.75 * (1.0 - Math.pow(ratio, 1.0 / 2.2));
}

/** Bipolar DJ filter [-1..+1]: <0 sweeps Low-Pass (18kHz -> 85Hz), >0 sweeps High-Pass (30Hz -> 9.5kHz), 0 = bypass. */
export function computeDjFilterParams(djFilter: number): DjFilterConfig {
  const v = Math.max(-1, Math.min(1, djFilter));
  if (Math.abs(v) < 0.02) {
    return { type: 'allpass', frequency: 1000, q: 0.707, active: false };
  }
  if (v < 0) {
    const amount = Math.abs(v);
    const freq = 18000 * Math.pow(85 / 18000, amount);
    return {
      type: 'lowpass',
      frequency: Math.round(freq),
      q: Number((1.0 + 2.4 * amount).toFixed(2)),
      active: true,
    };
  }
  const freq = 30 * Math.pow(9500 / 30, v);
  return {
    type: 'highpass',
    frequency: Math.round(freq),
    q: Number((1.0 + 2.4 * v).toFixed(2)),
    active: true,
  };
}

/** Intelligent Mute & Solo rules supporting multiple simultaneous solos.
 * - If no track is soloed: track is audible iff !mute.
 * - If one or more tracks are soloed: track is audible iff solo && !mute.
 */
export function computeTrackAudibility(tracks: Track[]): Map<string, boolean> {
  const anySolo = tracks.some((t) => t.mixer.solo);
  const result = new Map<string, boolean>();
  for (const track of tracks) {
    const audible = anySolo ? track.mixer.solo && !track.mixer.mute : !track.mixer.mute;
    result.set(track.id, audible);
  }
  return result;
}

/** Plan clip dispatches falling inside a short predictive lookahead window [windowStartSec, windowEndSec). */
export function planLookaheadClipSlices(params: {
  tracks: Track[];
  windowStartSec: number;
  windowEndSec: number;
  sampleRate?: number;
  alreadyScheduledKeys: Set<string>;
  loopGeneration?: number;
}): ScheduledClipSlice[] {
  const sr = params.sampleRate ?? ENGINE_SAMPLE_RATE;
  const gen = params.loopGeneration ?? 0;
  const slices: ScheduledClipSlice[] = [];

  for (const track of params.tracks) {
    for (const clip of track.clips) {
      if (clip.muted || clip.duration_samples <= 0) continue;

      const rate = clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1.0;
      const clipStartSec = clip.start_sample / sr;
      const clipTimelineDurationSec = clip.duration_samples / sr / rate;
      const clipEndSec = clipStartSec + clipTimelineDurationSec;

      // Skip clips completely outside the current lookahead window
      if (clipEndSec <= params.windowStartSec || clipStartSec >= params.windowEndSec) {
        continue;
      }

      const scheduleKey = `${gen}:${track.id}:${clip.id}`;
      if (params.alreadyScheduledKeys.has(scheduleKey)) {
        continue;
      }

      const effectiveStartSec = Math.max(clipStartSec, params.windowStartSec);
      const whenOffsetSec = Math.max(0, effectiveStartSec - params.windowStartSec);
      const elapsedInsideClipSec = effectiveStartSec - clipStartSec;
      const bufferOffsetSec = clip.offset_samples / sr + elapsedInsideClipSec * rate;
      const remainingTimelineSec = clipEndSec - effectiveStartSec;
      const playDurationSec = Math.max(0, remainingTimelineSec * rate);

      if (playDurationSec <= 0.001) continue;

      const clipFadeInSec = Math.max(MICRO_FADE_SECONDS, clip.fade_in_samples / sr);
      const clipFadeOutSec = Math.max(MICRO_FADE_SECONDS, clip.fade_out_samples / sr);
      const safeFadeIn = Math.min(clipFadeInSec, remainingTimelineSec * 0.45);
      const safeFadeOut = Math.min(clipFadeOutSec, remainingTimelineSec * 0.45);

      slices.push({
        trackId: track.id,
        clipId: clip.id,
        whenOffsetSec,
        bufferOffsetSec,
        playDurationSec,
        playbackRate: rate,
        clipGain: dbToLinearGain(clip.gain_db),
        fadeInSec: elapsedInsideClipSec > 0.001 ? MICRO_FADE_SECONDS : safeFadeIn,
        fadeOutSec: safeFadeOut,
        scheduleKey,
      });
    }
  }

  return slices;
}

/** Plan synchronized metronome clicks inside [windowStartSec, windowEndSec). */
export function planLookaheadMetronomeBeats(params: {
  beats: BeatMarker[];
  windowStartSec: number;
  windowEndSec: number;
  alreadyScheduledKeys: Set<string>;
  loopGeneration?: number;
}): ScheduledMetronomeTick[] {
  const gen = params.loopGeneration ?? 0;
  const ticks: ScheduledMetronomeTick[] = [];

  for (const beat of params.beats) {
    if (beat.time_seconds < params.windowStartSec || beat.time_seconds >= params.windowEndSec) {
      continue;
    }
    const scheduleKey = `metro:${gen}:${beat.index}`;
    if (params.alreadyScheduledKeys.has(scheduleKey)) {
      continue;
    }
    ticks.push({
      beatIndex: beat.index,
      whenOffsetSec: Math.max(0, beat.time_seconds - params.windowStartSec),
      isDownbeat: beat.is_downbeat,
      frequencyHz: beat.is_downbeat ? 1560 : 1040,
      scheduleKey,
    });
  }

  return ticks;
}

/** Snap a sample position to the nearest beat marker when within snap tolerance. */
export function snapSampleToBeatGrid(sample: number, beats: BeatMarker[]): number {
  if (beats.length === 0) return Math.max(0, Math.round(sample));
  let nearest = beats[0].sample_position;
  let bestDist = Math.abs(sample - nearest);
  for (let i = 1; i < beats.length; i += 1) {
    const dist = Math.abs(sample - beats[i].sample_position);
    if (dist < bestDist) {
      bestDist = dist;
      nearest = beats[i].sample_position;
    }
  }
  return Math.max(0, nearest);
}

/** Split a TimelineClip into two contiguous sample-accurate clips at splitSample. */
export function splitClipAtSample(
  clip: TimelineClip,
  splitSample: number,
  makeId: () => string,
): [TimelineClip, TimelineClip] | null {
  const rate = clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1.0;
  const clipStart = clip.start_sample;
  const timelineDuration = Math.round(clip.duration_samples / rate);
  const clipEnd = clipStart + timelineDuration;

  // Require at least 256 samples on each side of the cut
  if (splitSample <= clipStart + 256 || splitSample >= clipEnd - 256) {
    return null;
  }

  const leftTimelineSamples = splitSample - clipStart;
  const leftSourceSamples = Math.round(leftTimelineSamples * rate);
  const rightSourceSamples = clip.duration_samples - leftSourceSamples;
  if (leftSourceSamples <= 0 || rightSourceSamples <= 0) {
    return null;
  }

  const leftClip: TimelineClip = {
    ...clip,
    duration_samples: leftSourceSamples,
    fade_out_samples: Math.max(220, Math.min(clip.fade_out_samples, Math.floor(leftSourceSamples / 4))),
  };

  const rightClip: TimelineClip = {
    ...clip,
    id: makeId(),
    name: `${clip.name} (2)`,
    start_sample: splitSample,
    offset_samples: clip.offset_samples + leftSourceSamples,
    duration_samples: rightSourceSamples,
    fade_in_samples: Math.max(220, Math.min(clip.fade_in_samples, Math.floor(rightSourceSamples / 4))),
  };

  return [leftClip, rightClip];
}
