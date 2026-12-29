/** Pure audio DSP, mixer curve, DJ filter, rhythmic grid (1/16..4 bars), folder grouping, and lookahead scheduling math. */

import type {
  BeatMarker,
  GridDivision,
  TimelineClip,
  Track,
  TrackFolderId,
} from '../types/studio';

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
  /** Optional cached transform key if this clip plays an offline processed WAV */
  bufferKey: string;
  whenOffsetSec: number;
  bufferOffsetSec: number;
  playDurationSec: number;
  playbackRate: number;
  clipGain: number;
  fadeInSec: number;
  fadeOutSec: number;
  scheduleKey: string;
}

export interface ScheduledMetronomeTick {
  beatIndex: number;
  whenOffsetSec: number;
  isDownbeat: boolean;
  frequencyHz: number;
  scheduleKey: string;
}

export interface TrackFolderDescriptor {
  id: TrackFolderId;
  label: string;
  color: string;
  tracks: Track[];
}

export const GRID_DIVISIONS: Array<{ id: GridDivision; label: string; beats: number }> = [
  { id: 'off', label: 'Livre', beats: 0 },
  { id: '1/16', label: '1/16', beats: 0.25 },
  { id: '1/8', label: '1/8', beats: 0.5 },
  { id: '1/4', label: '1/4 (Beat)', beats: 1 },
  { id: '1/2', label: '1/2', beats: 2 },
  { id: '1bar', label: '1 Compasso', beats: 4 },
  { id: '2bars', label: '2 Compassos', beats: 8 },
  { id: '4bars', label: '4 Compassos', beats: 16 },
];

export const FOLDER_META: Record<TrackFolderId, { label: string; color: string }> = {
  vocals: { label: 'Vocais', color: '#e29b38' },
  drums: { label: 'Bateria & Beats', color: '#38bdf8' },
  bass: { label: 'Baixos', color: '#2cc487' },
  synths: { label: 'Synths, Leads & Instrumentos', color: '#f97316' },
  fx: { label: 'Efeitos & Residuais', color: '#94a3b8' },
};

export function classifyTrackFolder(track: Track): TrackFolderId {
  switch (track.role) {
    case 'vocals':
    case 'lead_vocals':
    case 'backing_vocals':
      return 'vocals';
    case 'drums':
    case 'kick':
    case 'snare':
    case 'hihat':
    case 'toms':
    case 'cymbals_percussion':
    case 'drums_residual':
    case 'percussion':
      return 'drums';
    case 'bass':
    case 'sub_bass':
    case 'mid_bass':
      return 'bass';
    case 'guitar':
    case 'piano':
    case 'synth':
    case 'lead_synth':
    case 'pad':
    case 'arpeggio':
    case 'strings':
    case 'brass':
      return 'synths';
    default:
      return 'fx';
  }
}

export function groupTracksIntoFolders(tracks: Track[]): TrackFolderDescriptor[] {
  const order: TrackFolderId[] = ['vocals', 'drums', 'bass', 'synths', 'fx'];
  const map = new Map<TrackFolderId, Track[]>();
  for (const id of order) {
    map.set(id, []);
  }
  for (const trk of tracks) {
    const folderId = classifyTrackFolder(trk);
    map.get(folderId)?.push(trk);
  }
  return order
    .map((id) => ({
      id,
      label: FOLDER_META[id].label,
      color: FOLDER_META[id].color,
      tracks: map.get(id) ?? [],
    }))
    .filter((g) => g.tracks.length > 0);
}

/** Map Portuguese/English free-text descriptions to canonical studio labels for live UI feedback. */
export function mapMusicalTermPreview(prompt: string): { label: string; category: string } {
  const p = prompt.toLowerCase().trim();
  if (!p) return { label: 'Camada Personalizada', category: 'Efeitos & Residuais' };
  if (/guitar|guitarra|viol[aã]o|riff/.test(p)) return { label: 'Solo de Guitarra', category: 'Synths & Instrumentos' };
  if (/ad-?lib|eco vocal|grito|backing|coro|voz/.test(p)) return { label: 'Ad-Libs Vocais', category: 'Vocais' };
  if (/percuss|conga|bongo|shaker|pandeiro|clap|palma|tambor/.test(p)) return { label: 'Percussões', category: 'Bateria & Beats' };
  if (/lead|melod|solo|hook/.test(p)) return { label: 'Synth Lead', category: 'Synths & Leads' };
  if (/pad|ambient|atmos|drone|colch/.test(p)) return { label: 'Synth Pad', category: 'Synths & Leads' };
  if (/arp|arpej|pluck|sequenc|bell|sino/.test(p)) return { label: 'Arpejo', category: 'Synths & Leads' };
  if (/string|corda|violin|cello|orquestr/.test(p)) return { label: 'Cordas', category: 'Synths & Instrumentos' };
  if (/brass|metai|metal|horn|trompet|trumpet|sax/.test(p)) return { label: 'Metais', category: 'Synths & Instrumentos' };
  if (/fx|effect|efeit|riser|sweep|noise|whoosh|impact/.test(p)) return { label: 'Risers & FX', category: 'Efeitos & Residuais' };
  if (/synth|sintet/.test(p)) return { label: 'Synth', category: 'Synths & Leads' };
  return { label: prompt.trim().slice(0, 32), category: 'Personalizado (IA)' };
}

/** Format playhead time as Bar:Beat:Sixteenth (e.g., 001:1:1). */
export function formatBarsBeats(
  seconds: number,
  bpm: number,
  downbeatOffsetSeconds = 0,
  beatsPerBar = 4,
): string {
  const safeBpm = bpm > 0 ? bpm : 120;
  const relSec = Math.max(0, seconds - downbeatOffsetSeconds);
  const totalBeats = relSec * (safeBpm / 60);
  const bar = Math.floor(totalBeats / beatsPerBar) + 1;
  const beatInBar = Math.floor(totalBeats % beatsPerBar) + 1;
  const sixteenth = Math.floor((totalBeats - Math.floor(totalBeats)) * 4) + 1;
  return `${String(bar).padStart(3, '0')}:${beatInBar}:${sixteenth}`;
}

/** Convert GridDivision to number of beats (respecting beatsPerBar for bar divisions). */
export function gridDivisionToBeats(division: GridDivision, beatsPerBar = 4): number {
  switch (division) {
    case 'off':
      return 0;
    case '1/16':
      return 0.25;
    case '1/8':
      return 0.5;
    case '1/4':
      return 1;
    case '1/2':
      return 2;
    case '1bar':
      return beatsPerBar;
    case '2bars':
      return beatsPerBar * 2;
    case '4bars':
      return beatsPerBar * 4;
  }
}

/** Snap a sample position to the chosen rhythmic grid (1/16 up to 4 bars) aligned to downbeatOffsetSamples. */
export function snapSampleToGridDivision(
  sample: number,
  bpm: number,
  division: GridDivision,
  downbeatOffsetSamples = 0,
  sampleRate = ENGINE_SAMPLE_RATE,
  beatsPerBar = 4,
): number {
  const clamped = Math.max(0, Math.round(sample));
  const stepBeats = gridDivisionToBeats(division, beatsPerBar);
  if (stepBeats <= 0 || bpm <= 0) {
    return clamped;
  }
  const stepSamples = (60 / bpm) * sampleRate * stepBeats;
  if (stepSamples <= 0) return clamped;
  const relative = clamped - downbeatOffsetSamples;
  const snapped = Math.round(relative / stepSamples) * stepSamples + downbeatOffsetSamples;
  return Math.max(0, Math.round(snapped));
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
  if (p >= 0.75) {
    return Number((((p - 0.75) / 0.25) * 6.0).toFixed(2));
  }
  const norm = p / 0.75;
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

/** Intelligent Mute & Solo rules supporting multiple simultaneous solos. */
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
  globalSpeedRatio?: number;
  alreadyScheduledKeys: Set<string>;
  loopGeneration?: number;
}): ScheduledClipSlice[] {
  const sr = params.sampleRate ?? ENGINE_SAMPLE_RATE;
  const globalSpeed = params.globalSpeedRatio && params.globalSpeedRatio > 0 ? params.globalSpeedRatio : 1.0;
  const gen = params.loopGeneration ?? 0;
  const slices: ScheduledClipSlice[] = [];

  for (const track of params.tracks) {
    for (const clip of track.clips) {
      if (clip.muted || clip.duration_samples <= 0) continue;

      const hasCachedTransform = Boolean(clip.processed_cache_key);
      // If clip already uses an offline cached speed/pitch/reverse buffer, play it at 1x * globalSpeed
      const clipRate = hasCachedTransform
        ? 1.0
        : clip.time_stretch_ratio > 0
          ? clip.time_stretch_ratio
          : 1.0;
      const effectiveRate = clipRate * globalSpeed;

      const clipStartSec = clip.start_sample / sr;
      const clipTimelineDurationSec = clip.duration_samples / sr / clipRate;
      const clipEndSec = clipStartSec + clipTimelineDurationSec;

      if (clipEndSec <= params.windowStartSec || clipStartSec >= params.windowEndSec) {
        continue;
      }

      const scheduleKey = `${gen}:${track.id}:${clip.id}`;
      if (params.alreadyScheduledKeys.has(scheduleKey)) {
        continue;
      }

      const effectiveStartSec = Math.max(clipStartSec, params.windowStartSec);
      const whenOffsetSec = Math.max(0, (effectiveStartSec - params.windowStartSec) / globalSpeed);
      const elapsedInsideClipSec = effectiveStartSec - clipStartSec;
      const baseBufferOffsetSec = hasCachedTransform ? 0 : clip.offset_samples / sr;
      const bufferOffsetSec = baseBufferOffsetSec + elapsedInsideClipSec * clipRate;
      const remainingTimelineSec = clipEndSec - effectiveStartSec;
      const playDurationSec = Math.max(0, remainingTimelineSec * clipRate);

      if (playDurationSec <= 0.001) continue;

      const clipFadeInSec = Math.max(MICRO_FADE_SECONDS, clip.fade_in_samples / sr / globalSpeed);
      const clipFadeOutSec = Math.max(MICRO_FADE_SECONDS, clip.fade_out_samples / sr / globalSpeed);
      const wallRemaining = remainingTimelineSec / globalSpeed;
      const safeFadeIn = Math.min(clipFadeInSec, wallRemaining * 0.45);
      const safeFadeOut = Math.min(clipFadeOutSec, wallRemaining * 0.45);

      slices.push({
        trackId: track.id,
        clipId: clip.id,
        bufferKey: hasCachedTransform ? `transform:${clip.processed_cache_key}` : track.id,
        whenOffsetSec,
        bufferOffsetSec,
        playDurationSec,
        playbackRate: effectiveRate,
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
  globalSpeedRatio?: number;
  alreadyScheduledKeys: Set<string>;
  loopGeneration?: number;
}): ScheduledMetronomeTick[] {
  const gen = params.loopGeneration ?? 0;
  const globalSpeed = params.globalSpeedRatio && params.globalSpeedRatio > 0 ? params.globalSpeedRatio : 1.0;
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
      whenOffsetSec: Math.max(0, (beat.time_seconds - params.windowStartSec) / globalSpeed),
      isDownbeat: beat.is_downbeat,
      frequencyHz: beat.is_downbeat ? 1560 : 1040,
      scheduleKey,
    });
  }

  return ticks;
}

/** Snap a sample position to the nearest beat marker. */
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
    processed_cache_key: null,
    processed_stream_url: null,
    fade_out_samples: Math.max(220, Math.min(clip.fade_out_samples, Math.floor(leftSourceSamples / 4))),
  };

  const rightClip: TimelineClip = {
    ...clip,
    id: makeId(),
    name: `${clip.name} (2)`,
    start_sample: splitSample,
    offset_samples: clip.offset_samples + leftSourceSamples,
    duration_samples: rightSourceSamples,
    processed_cache_key: null,
    processed_stream_url: null,
    fade_in_samples: Math.max(220, Math.min(clip.fade_in_samples, Math.floor(rightSourceSamples / 4))),
  };

  return [leftClip, rightClip];
}
