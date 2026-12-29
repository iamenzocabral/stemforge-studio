/** Immutable DAW state manager with full Undo/Redo history, clip editing, and intelligent Mute/Solo. */

import { useSyncExternalStore } from 'react';
import {
  ENGINE_SAMPLE_RATE,
  computeTrackAudibility,
  snapSampleToBeatGrid,
  splitClipAtSample,
} from '../audio/audioMath';
import type {
  BeatGrid,
  MixerChannelState,
  Project,
  TimelineClip,
  Track,
} from '../types/studio';

export interface DawEditableSnapshot {
  tracks: Track[];
  masterMixer: MixerChannelState;
  beatGrid: BeatGrid;
}

export interface DawStoreState {
  projectId: string | null;
  projectName: string;
  numSamples: number;
  durationSeconds: number;
  sampleRate: number;
  present: DawEditableSnapshot;
  past: DawEditableSnapshot[];
  future: DawEditableSnapshot[];
  selectedTrackId: string | null;
  selectedClipId: string | null;
  loopEnabled: boolean;
  loopStartSeconds: number;
  loopEndSeconds: number;
  metronomeEnabled: boolean;
  snapToGrid: boolean;
  zoomLevel: number; // 1 = overview, 2 = medium, 4 = detail
  dirty: boolean;
}

const MAX_HISTORY = 100;

function cloneSnapshot(snap: DawEditableSnapshot): DawEditableSnapshot {
  return {
    tracks: snap.tracks.map((t) => ({
      ...t,
      mixer: { ...t.mixer },
      clips: t.clips.map((c) => ({ ...c })),
    })),
    masterMixer: { ...snap.masterMixer },
    beatGrid: {
      ...snap.beatGrid,
      beats: snap.beatGrid.beats.map((b) => ({ ...b })),
      sections: snap.beatGrid.sections.map((s) => ({ ...s })),
      harmonic_sources_used: [...snap.beatGrid.harmonic_sources_used],
    },
  };
}

function defaultMixer(): MixerChannelState {
  return {
    volume_db: 0,
    pan: 0,
    mute: false,
    solo: false,
    eq_low_db: 0,
    eq_mid_db: 0,
    eq_high_db: 0,
    dj_filter: 0,
    high_pass_hz: null,
    low_pass_hz: null,
    send_reverb: 0,
    send_delay: 0,
    phase_invert: false,
  };
}

function defaultBeatGrid(): BeatGrid {
  return {
    bpm: 120,
    detected_bpm: 120,
    tempo_multiplier: 1,
    bpm_confidence: 0,
    downbeat_offset_seconds: 0,
    downbeat_offset_samples: 0,
    time_signature_numerator: 4,
    time_signature_denominator: 4,
    musical_key: 'C',
    musical_scale: 'major',
    key_confidence: 0,
    harmonic_sources_used: [],
    beats: [],
    sections: [],
  };
}

let _clipSeq = 1;
function nextClipId(): string {
  _clipSeq += 1;
  return `clip_${Date.now().toString(36)}_${_clipSeq}`;
}

export class DawStore {
  private state: DawStoreState;
  private listeners = new Set<() => void>();

  constructor(initialProject?: Project) {
    this.state = {
      projectId: null,
      projectName: '',
      numSamples: 0,
      durationSeconds: 0,
      sampleRate: ENGINE_SAMPLE_RATE,
      present: {
        tracks: [],
        masterMixer: defaultMixer(),
        beatGrid: defaultBeatGrid(),
      },
      past: [],
      future: [],
      selectedTrackId: null,
      selectedClipId: null,
      loopEnabled: false,
      loopStartSeconds: 0,
      loopEndSeconds: 0,
      metronomeEnabled: false,
      snapToGrid: true,
      zoomLevel: 1,
      dirty: false,
    };
    if (initialProject) {
      this.loadProject(initialProject);
    }
  }

  public getState = (): DawStoreState => this.state;

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private emit(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  private commitEditable(mutator: (draft: DawEditableSnapshot) => void, recordHistory = true): void {
    const nextPresent = cloneSnapshot(this.state.present);
    mutator(nextPresent);

    const nextPast = recordHistory
      ? [...this.state.past.slice(-(MAX_HISTORY - 1)), cloneSnapshot(this.state.present)]
      : this.state.past;

    this.state = {
      ...this.state,
      present: nextPresent,
      past: nextPast,
      future: recordHistory ? [] : this.state.future,
      dirty: true,
    };
    this.emit();
  }

  public loadProject(project: Project): void {
    // Select playable leaf tracks (12-16+ specialized layers); fallback to master if not separated
    const leafTracks = project.tracks.filter((t) => t.is_leaf && t.role !== 'master');
    const activeTracks = leafTracks.length > 0 ? leafTracks : project.tracks;

    const normalizedTracks = activeTracks.map((t) => ({
      ...t,
      mixer: { ...defaultMixer(), ...t.mixer, dj_filter: t.mixer.dj_filter ?? 0 },
      clips:
        t.clips.length > 0
          ? t.clips.map((c) => ({ ...c }))
          : [
              {
                id: `clip_${t.id}`,
                track_id: t.id,
                name: t.name,
                source_audio_path: t.audio_path ?? '',
                start_sample: 0,
                start_beat: 0,
                duration_samples: t.num_samples || project.num_samples,
                offset_samples: 0,
                gain_db: 0,
                fade_in_samples: 220,
                fade_out_samples: 220,
                time_stretch_ratio: 1,
                pitch_semitones: 0,
                muted: false,
                color: t.color,
              },
            ],
    }));

    const firstSec = project.beat_grid.sections?.[0];
    const loopEnd = firstSec ? firstSec.end_seconds : Math.min(project.duration_seconds, 4.0);

    this.state = {
      ...this.state,
      projectId: project.id,
      projectName: project.name,
      numSamples: project.num_samples,
      durationSeconds: project.duration_seconds,
      sampleRate: project.sample_rate || ENGINE_SAMPLE_RATE,
      present: {
        tracks: normalizedTracks,
        masterMixer: { ...defaultMixer(), ...project.master_mixer },
        beatGrid: {
          ...defaultBeatGrid(),
          ...project.beat_grid,
          beats: project.beat_grid.beats ?? [],
          sections: project.beat_grid.sections ?? [],
          harmonic_sources_used: project.beat_grid.harmonic_sources_used ?? [],
        },
      },
      past: [],
      future: [],
      selectedTrackId: normalizedTracks[0]?.id ?? null,
      selectedClipId: normalizedTracks[0]?.clips[0]?.id ?? null,
      loopEnabled: false,
      loopStartSeconds: 0,
      loopEndSeconds: loopEnd,
      dirty: false,
    };
    this.emit();
  }

  public canUndo(): boolean {
    return this.state.past.length > 0;
  }

  public canRedo(): boolean {
    return this.state.future.length > 0;
  }

  public undo(): boolean {
    if (this.state.past.length === 0) return false;
    const previous = this.state.past[this.state.past.length - 1];
    const nextPast = this.state.past.slice(0, -1);
    const nextFuture = [cloneSnapshot(this.state.present), ...this.state.future].slice(0, MAX_HISTORY);

    this.state = {
      ...this.state,
      present: cloneSnapshot(previous),
      past: nextPast,
      future: nextFuture,
      dirty: true,
    };
    this.emit();
    return true;
  }

  public redo(): boolean {
    if (this.state.future.length === 0) return false;
    const next = this.state.future[0];
    const nextFuture = this.state.future.slice(1);
    const nextPast = [...this.state.past, cloneSnapshot(this.state.present)].slice(-MAX_HISTORY);

    this.state = {
      ...this.state,
      present: cloneSnapshot(next),
      past: nextPast,
      future: nextFuture,
      dirty: true,
    };
    this.emit();
    return true;
  }

  public selectClip(trackId: string | null, clipId: string | null): void {
    this.state = { ...this.state, selectedTrackId: trackId, selectedClipId: clipId };
    this.emit();
  }

  public splitClip(trackId: string, clipId: string, splitSample: number): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return false;

    const targetSample = this.state.snapToGrid
      ? snapSampleToBeatGrid(splitSample, this.state.present.beatGrid.beats)
      : Math.round(splitSample);

    const parts = splitClipAtSample(clip, targetSample, nextClipId);
    if (!parts) return false;

    const [leftClip, rightClip] = parts;
    this.commitEditable((draft) => {
      const targetTrack = draft.tracks.find((t) => t.id === trackId);
      if (!targetTrack) return;
      const idx = targetTrack.clips.findIndex((c) => c.id === clipId);
      if (idx === -1) return;
      targetTrack.clips.splice(idx, 1, leftClip, rightClip);
      targetTrack.clips.sort((a, b) => a.start_sample - b.start_sample);
    });
    this.selectClip(trackId, rightClip.id);
    return true;
  }

  public moveClip(trackId: string, clipId: string, newStartSample: number, useSnap?: boolean): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return false;

    const shouldSnap = useSnap ?? this.state.snapToGrid;
    const clamped = Math.max(0, Math.round(newStartSample));
    const finalSample = shouldSnap
      ? snapSampleToBeatGrid(clamped, this.state.present.beatGrid.beats)
      : clamped;

    if (finalSample === clip.start_sample) return false;

    const bpm = this.state.present.beatGrid.bpm || 120;
    const samplesPerBeat = (60 / bpm) * this.state.sampleRate;

    this.commitEditable((draft) => {
      const targetTrack = draft.tracks.find((t) => t.id === trackId);
      const targetClip = targetTrack?.clips.find((c) => c.id === clipId);
      if (!targetTrack || !targetClip) return;
      targetClip.start_sample = finalSample;
      targetClip.start_beat = Number((finalSample / samplesPerBeat).toFixed(3));
      targetTrack.clips.sort((a, b) => a.start_sample - b.start_sample);
    });
    return true;
  }

  public trimClip(
    trackId: string,
    clipId: string,
    patch: { startSample?: number; durationSamples?: number; offsetSamples?: number },
  ): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return false;

    this.commitEditable((draft) => {
      const targetClip = draft.tracks
        .find((t) => t.id === trackId)
        ?.clips.find((c) => c.id === clipId);
      if (!targetClip) return;
      if (patch.startSample !== undefined) {
        targetClip.start_sample = Math.max(0, Math.round(patch.startSample));
      }
      if (patch.offsetSamples !== undefined) {
        targetClip.offset_samples = Math.max(0, Math.round(patch.offsetSamples));
      }
      if (patch.durationSamples !== undefined) {
        targetClip.duration_samples = Math.max(256, Math.round(patch.durationSamples));
      }
    });
    return true;
  }

  public updateClipProps(
    trackId: string,
    clipId: string,
    patch: Partial<
      Pick<
        TimelineClip,
        'gain_db' | 'fade_in_samples' | 'fade_out_samples' | 'time_stretch_ratio' | 'muted' | 'name'
      >
    >,
  ): void {
    this.commitEditable((draft) => {
      const targetClip = draft.tracks
        .find((t) => t.id === trackId)
        ?.clips.find((c) => c.id === clipId);
      if (!targetClip) return;
      Object.assign(targetClip, patch);
    });
  }

  public duplicateClip(trackId: string, clipId: string): TimelineClip | null {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return null;

    const rate = clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1;
    const copy: TimelineClip = {
      ...clip,
      id: nextClipId(),
      name: `${clip.name} (Cópia)`,
      start_sample: clip.start_sample + Math.round(clip.duration_samples / rate),
    };
    this.commitEditable((draft) => {
      const targetTrack = draft.tracks.find((t) => t.id === trackId);
      if (!targetTrack) return;
      targetTrack.clips.push(copy);
      targetTrack.clips.sort((a, b) => a.start_sample - b.start_sample);
    });
    this.selectClip(trackId, copy.id);
    return copy;
  }

  public deleteClip(trackId: string, clipId: string): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    if (!track || !track.clips.some((c) => c.id === clipId)) return false;

    this.commitEditable((draft) => {
      const targetTrack = draft.tracks.find((t) => t.id === trackId);
      if (!targetTrack) return;
      targetTrack.clips = targetTrack.clips.filter((c) => c.id !== clipId);
    });
    if (this.state.selectedClipId === clipId) {
      this.selectClip(trackId, null);
    }
    return true;
  }

  public setTrackMixer(
    trackId: string,
    patch: Partial<MixerChannelState>,
    recordHistory = true,
  ): void {
    this.commitEditable((draft) => {
      const track = draft.tracks.find((t) => t.id === trackId);
      if (!track) return;
      track.mixer = { ...track.mixer, ...patch };
    }, recordHistory);
  }

  public toggleTrackMute(trackId: string): void {
    this.commitEditable((draft) => {
      const track = draft.tracks.find((t) => t.id === trackId);
      if (!track) return;
      track.mixer.mute = !track.mixer.mute;
    });
  }

  public toggleTrackSolo(trackId: string): void {
    this.commitEditable((draft) => {
      const track = draft.tracks.find((t) => t.id === trackId);
      if (!track) return;
      const nextSolo = !track.mixer.solo;
      track.mixer.solo = nextSolo;
      // If user explicitly solos a muted track, unmute it so it becomes audible immediately
      if (nextSolo && track.mixer.mute) {
        track.mixer.mute = false;
      }
    });
  }

  public getTrackAudibility(): Map<string, boolean> {
    return computeTrackAudibility(this.state.present.tracks);
  }

  public setMasterMixer(patch: Partial<MixerChannelState>, recordHistory = true): void {
    this.commitEditable((draft) => {
      draft.masterMixer = { ...draft.masterMixer, ...patch };
    }, recordHistory);
  }

  public setBeatGrid(beatGrid: BeatGrid): void {
    this.commitEditable((draft) => {
      draft.beatGrid = {
        ...beatGrid,
        beats: beatGrid.beats.map((b) => ({ ...b })),
        sections: beatGrid.sections.map((s) => ({ ...s })),
        harmonic_sources_used: [...beatGrid.harmonic_sources_used],
      };
    });
  }

  public setLoop(enabled: boolean, startSeconds?: number, endSeconds?: number): void {
    const start = startSeconds ?? this.state.loopStartSeconds;
    const end = endSeconds ?? this.state.loopEndSeconds;
    this.state = {
      ...this.state,
      loopEnabled: enabled,
      loopStartSeconds: Math.max(0, start),
      loopEndSeconds: Math.max(Math.max(0, start) + 0.1, end),
    };
    this.emit();
  }

  public setMetronome(enabled: boolean): void {
    this.state = { ...this.state, metronomeEnabled: enabled };
    this.emit();
  }

  public setSnapToGrid(enabled: boolean): void {
    this.state = { ...this.state, snapToGrid: enabled };
    this.emit();
  }

  public setZoomLevel(zoomLevel: number): void {
    this.state = { ...this.state, zoomLevel: Math.max(1, Math.min(4, zoomLevel)) };
    this.emit();
  }

  public markSaved(): void {
    if (!this.state.dirty) return;
    this.state = { ...this.state, dirty: false };
    this.emit();
  }
}

export function useDawStore(store: DawStore): DawStoreState {
  return useSyncExternalStore(store.subscribe, store.getState, store.getState);
}
