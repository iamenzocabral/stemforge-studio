/** Immutable DAW state manager with 100-step Undo/Redo, 1/16..4-bar rhythmic grid, multi-track block selection, folder controls, and offline clip transforms. */

import { useSyncExternalStore } from 'react';
import {
  ENGINE_SAMPLE_RATE,
  computeTrackAudibility,
  snapSampleToGridDivision,
  splitClipAtSample,
} from '../audio/audioMath';
import type {
  BeatGrid,
  ExtractionBackupRecord,
  GridDivision,
  MixerChannelState,
  Project,
  TimelineClip,
  Track,
  TransformAudioResponse,
} from '../types/studio';

export interface ClipSelectionRef {
  trackId: string;
  clipId: string;
}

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
  extractionHistory: ExtractionBackupRecord[];
  selectedTrackId: string | null;
  selectedClipId: string | null;
  selectedClips: ClipSelectionRef[];
  loopEnabled: boolean;
  loopStartSeconds: number;
  loopEndSeconds: number;
  metronomeEnabled: boolean;
  snapToGrid: boolean;
  gridDivision: GridDivision;
  globalSpeedRatio: number;
  zoomLevel: number; // 1.0 .. 8.0 continuous smooth zoom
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
      extractionHistory: [],
      selectedTrackId: null,
      selectedClipId: null,
      selectedClips: [],
      loopEnabled: false,
      loopStartSeconds: 0,
      loopEndSeconds: 0,
      metronomeEnabled: false,
      snapToGrid: true,
      gridDivision: '1/4',
      globalSpeedRatio: 1.0,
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

  private snapSample(sample: number, useSnap?: boolean): number {
    const active = useSnap ?? (this.state.snapToGrid && this.state.gridDivision !== 'off');
    if (!active) return Math.max(0, Math.round(sample));
    const division: GridDivision = this.state.gridDivision === 'off' ? '1/4' : this.state.gridDivision;
    const bg = this.state.present.beatGrid;
    return snapSampleToGridDivision(
      sample,
      bg.bpm || 120,
      division,
      bg.downbeat_offset_samples || 0,
      this.state.sampleRate,
      bg.time_signature_numerator || 4,
    );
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

  private normalizeTrack(t: Track, fallbackNumSamples: number): Track {
    return {
      ...t,
      mixer: { ...defaultMixer(), ...t.mixer, dj_filter: t.mixer.dj_filter ?? 0 },
      clips:
        t.clips.length > 0
          ? t.clips.map((c) => ({ ...c, reversed: c.reversed ?? false }))
          : [
              {
                id: `clip_${t.id}`,
                track_id: t.id,
                name: t.name,
                source_audio_path: t.audio_path ?? '',
                start_sample: 0,
                start_beat: 0,
                duration_samples: t.num_samples || fallbackNumSamples,
                offset_samples: 0,
                gain_db: 0,
                fade_in_samples: 220,
                fade_out_samples: 220,
                time_stretch_ratio: 1,
                pitch_semitones: 0,
                reversed: false,
                processed_cache_key: null,
                processed_stream_url: null,
                muted: false,
                color: t.color,
              },
            ],
    };
  }

  public loadProject(project: Project): void {
    const leafTracks = project.tracks.filter((t) => t.is_leaf && t.role !== 'master');
    const activeTracks = leafTracks.length > 0 ? leafTracks : project.tracks;
    const normalizedTracks = activeTracks.map((t) => this.normalizeTrack(t, project.num_samples));

    const firstSec = project.beat_grid.sections?.[0];
    const loopEnd = firstSec ? firstSec.end_seconds : Math.min(project.duration_seconds, 4.0);
    const firstTrack = normalizedTracks[0];
    const firstClip = firstTrack?.clips[0];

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
      extractionHistory: project.extraction_history ?? [],
      selectedTrackId: firstTrack?.id ?? null,
      selectedClipId: firstClip?.id ?? null,
      selectedClips: firstTrack && firstClip ? [{ trackId: firstTrack.id, clipId: firstClip.id }] : [],
      loopEnabled: false,
      loopStartSeconds: 0,
      loopEndSeconds: loopEnd,
      dirty: false,
    };
    this.emit();
  }

  /** Merge newly extracted or undone tracks from backend without disturbing ongoing playback or user mixer settings. */
  public mergeBackendProject(updatedProject: Project): {
    addedTrackIds: string[];
    updatedTrackIds: string[];
    removedTrackIds: string[];
  } {
    const leafTracks = updatedProject.tracks.filter((t) => t.is_leaf && t.role !== 'master');
    const incomingList = (leafTracks.length > 0 ? leafTracks : updatedProject.tracks).map((t) =>
      this.normalizeTrack(t, updatedProject.num_samples),
    );
    const existingById = new Map(this.state.present.tracks.map((t) => [t.id, t]));
    const incomingIds = new Set(incomingList.map((t) => t.id));

    const addedTrackIds: string[] = [];
    const updatedTrackIds: string[] = [];
    const removedTrackIds: string[] = [];

    for (const existing of this.state.present.tracks) {
      if (!incomingIds.has(existing.id)) {
        removedTrackIds.push(existing.id);
      }
    }

    const mergedTracks = incomingList.map((inc) => {
      const prev = existingById.get(inc.id);
      if (!prev) {
        addedTrackIds.push(inc.id);
        return inc;
      }
      if (prev.rms_dbfs !== inc.rms_dbfs || prev.is_residual !== inc.is_residual) {
        updatedTrackIds.push(inc.id);
      }
      // Preserve user's custom track name, mixer faders/EQ, and clip edits while updating waveform/rms/residual flags
      return {
        ...inc,
        name: prev.name,
        mixer: { ...prev.mixer },
        clips: prev.clips.map((c) => ({ ...c })),
      };
    });

    this.state = {
      ...this.state,
      present: {
        ...this.state.present,
        tracks: mergedTracks,
      },
      extractionHistory: updatedProject.extraction_history ?? [],
    };
    this.emit();
    return { addedTrackIds, updatedTrackIds, removedTrackIds };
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

  public selectClip(trackId: string | null, clipId: string | null, additive = false): void {
    if (!trackId || !clipId) {
      this.state = { ...this.state, selectedTrackId: null, selectedClipId: null, selectedClips: [] };
      this.emit();
      return;
    }

    if (additive) {
      const exists = this.state.selectedClips.some(
        (s) => s.trackId === trackId && s.clipId === clipId,
      );
      const nextList = exists
        ? this.state.selectedClips.filter((s) => !(s.trackId === trackId && s.clipId === clipId))
        : [...this.state.selectedClips, { trackId, clipId }];
      const primary = nextList[nextList.length - 1] ?? null;
      this.state = {
        ...this.state,
        selectedTrackId: primary?.trackId ?? null,
        selectedClipId: primary?.clipId ?? null,
        selectedClips: nextList,
      };
      this.emit();
      return;
    }

    this.state = {
      ...this.state,
      selectedTrackId: trackId,
      selectedClipId: clipId,
      selectedClips: [{ trackId, clipId }],
    };
    this.emit();
  }

  /** Select a multi-track block of clips intersecting [startSample, endSample] across specified tracks. */
  public selectBlockInRange(trackIds: string[], startSample: number, endSample: number): number {
    const s0 = Math.min(startSample, endSample);
    const s1 = Math.max(startSample, endSample);
    const allowed = new Set(trackIds);
    const hits: ClipSelectionRef[] = [];

    for (const track of this.state.present.tracks) {
      if (allowed.size > 0 && !allowed.has(track.id)) continue;
      for (const clip of track.clips) {
        const rate = clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1;
        const cStart = clip.start_sample;
        const cEnd = cStart + Math.round(clip.duration_samples / rate);
        if (cEnd > s0 && cStart < s1) {
          hits.push({ trackId: track.id, clipId: clip.id });
        }
      }
    }

    const primary = hits[0] ?? null;
    this.state = {
      ...this.state,
      selectedTrackId: primary?.trackId ?? null,
      selectedClipId: primary?.clipId ?? null,
      selectedClips: hits,
    };
    this.emit();
    return hits.length;
  }

  public renameTrack(trackId: string, newName: string): void {
    const trimmed = newName.trim();
    if (!trimmed) return;
    this.commitEditable((draft) => {
      const trk = draft.tracks.find((t) => t.id === trackId);
      if (trk) {
        trk.name = trimmed;
      }
    });
  }

  public splitClip(trackId: string, clipId: string, splitSample: number): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return false;

    const targetSample = this.snapSample(splitSample);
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

  /** Cut ALL selected clips across multiple tracks at the exact snapped sample position in one atomic Undo step. */
  public splitSelectedClipsAtSample(splitSample: number): number {
    const targets =
      this.state.selectedClips.length > 0
        ? this.state.selectedClips
        : this.state.selectedTrackId && this.state.selectedClipId
          ? [{ trackId: this.state.selectedTrackId, clipId: this.state.selectedClipId }]
          : [];
    if (targets.length === 0) return 0;

    const targetSample = this.snapSample(splitSample);
    const planned: Array<{ trackId: string; clipId: string; parts: [TimelineClip, TimelineClip] }> = [];

    for (const ref of targets) {
      const trk = this.state.present.tracks.find((t) => t.id === ref.trackId);
      const clip = trk?.clips.find((c) => c.id === ref.clipId);
      if (!clip) continue;
      const parts = splitClipAtSample(clip, targetSample, nextClipId);
      if (parts) {
        planned.push({ trackId: ref.trackId, clipId: ref.clipId, parts });
      }
    }

    if (planned.length === 0) return 0;

    this.commitEditable((draft) => {
      for (const item of planned) {
        const trk = draft.tracks.find((t) => t.id === item.trackId);
        if (!trk) continue;
        const idx = trk.clips.findIndex((c) => c.id === item.clipId);
        if (idx === -1) continue;
        trk.clips.splice(idx, 1, item.parts[0], item.parts[1]);
        trk.clips.sort((a, b) => a.start_sample - b.start_sample);
      }
    });

    const newSelection = planned.map((p) => ({ trackId: p.trackId, clipId: p.parts[1].id }));
    this.state = {
      ...this.state,
      selectedTrackId: newSelection[0].trackId,
      selectedClipId: newSelection[0].clipId,
      selectedClips: newSelection,
    };
    this.emit();
    return planned.length;
  }

  public moveClip(trackId: string, clipId: string, newStartSample: number, useSnap?: boolean): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return false;

    const finalSample = this.snapSample(newStartSample, useSnap);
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

  /** Move all currently selected clips across multiple tracks together by deltaSamples in a single Undo step. */
  public moveSelectedClips(deltaSamples: number, useSnap?: boolean): boolean {
    if (this.state.selectedClips.length === 0) return false;
    const bpm = this.state.present.beatGrid.bpm || 120;
    const samplesPerBeat = (60 / bpm) * this.state.sampleRate;
    let moved = false;

    this.commitEditable((draft) => {
      for (const ref of this.state.selectedClips) {
        const trk = draft.tracks.find((t) => t.id === ref.trackId);
        const clip = trk?.clips.find((c) => c.id === ref.clipId);
        if (!trk || !clip) continue;
        const nextPos = this.snapSample(clip.start_sample + deltaSamples, useSnap);
        if (nextPos !== clip.start_sample) {
          clip.start_sample = nextPos;
          clip.start_beat = Number((nextPos / samplesPerBeat).toFixed(3));
          moved = true;
        }
        trk.clips.sort((a, b) => a.start_sample - b.start_sample);
      }
    });
    return moved;
  }

  public trimClip(
    trackId: string,
    clipId: string,
    patch: { startSample?: number; durationSamples?: number; offsetSamples?: number },
    recordHistory = true,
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
    }, recordHistory);
    return true;
  }

  public updateClipProps(
    trackId: string,
    clipId: string,
    patch: Partial<
      Pick<
        TimelineClip,
        | 'gain_db'
        | 'fade_in_samples'
        | 'fade_out_samples'
        | 'time_stretch_ratio'
        | 'pitch_semitones'
        | 'reversed'
        | 'processed_cache_key'
        | 'processed_stream_url'
        | 'muted'
        | 'name'
      >
    >,
    recordHistory = true,
  ): void {
    this.commitEditable((draft) => {
      const targetClip = draft.tracks
        .find((t) => t.id === trackId)
        ?.clips.find((c) => c.id === clipId);
      if (!targetClip) return;
      Object.assign(targetClip, patch);
    }, recordHistory);
  }

  public applyClipTransform(
    trackId: string,
    clipId: string,
    res: TransformAudioResponse,
  ): void {
    this.commitEditable((draft) => {
      const targetClip = draft.tracks
        .find((t) => t.id === trackId)
        ?.clips.find((c) => c.id === clipId);
      if (!targetClip) return;
      targetClip.pitch_semitones = res.pitch_semitones;
      targetClip.time_stretch_ratio = res.speed_ratio;
      targetClip.reversed = res.reversed;
      targetClip.processed_cache_key = res.cache_key;
      targetClip.processed_stream_url = res.stream_url;
      targetClip.duration_samples = res.num_samples;
    });
  }

  public duplicateClip(trackId: string, clipId: string): TimelineClip | null {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    const clip = track?.clips.find((c) => c.id === clipId);
    if (!track || !clip) return null;

    const rate = clip.processed_cache_key ? 1 : clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1;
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

  public duplicateSelectedClips(): number {
    if (this.state.selectedClips.length === 0) return 0;
    const created: ClipSelectionRef[] = [];
    this.commitEditable((draft) => {
      for (const ref of this.state.selectedClips) {
        const trk = draft.tracks.find((t) => t.id === ref.trackId);
        const clip = trk?.clips.find((c) => c.id === ref.clipId);
        if (!trk || !clip) continue;
        const rate = clip.processed_cache_key ? 1 : clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1;
        const copy: TimelineClip = {
          ...clip,
          id: nextClipId(),
          name: `${clip.name} (Cópia)`,
          start_sample: clip.start_sample + Math.round(clip.duration_samples / rate),
        };
        trk.clips.push(copy);
        trk.clips.sort((a, b) => a.start_sample - b.start_sample);
        created.push({ trackId: trk.id, clipId: copy.id });
      }
    });
    if (created.length > 0) {
      this.state = {
        ...this.state,
        selectedTrackId: created[0].trackId,
        selectedClipId: created[0].clipId,
        selectedClips: created,
      };
      this.emit();
    }
    return created.length;
  }

  public deleteClip(trackId: string, clipId: string): boolean {
    const track = this.state.present.tracks.find((t) => t.id === trackId);
    if (!track || !track.clips.some((c) => c.id === clipId)) return false;

    this.commitEditable((draft) => {
      const targetTrack = draft.tracks.find((t) => t.id === trackId);
      if (!targetTrack) return;
      targetTrack.clips = targetTrack.clips.filter((c) => c.id !== clipId);
    });
    const remaining = this.state.selectedClips.filter(
      (s) => !(s.trackId === trackId && s.clipId === clipId),
    );
    const primary = remaining[0] ?? null;
    this.state = {
      ...this.state,
      selectedTrackId: primary?.trackId ?? null,
      selectedClipId: primary?.clipId ?? null,
      selectedClips: remaining,
    };
    this.emit();
    return true;
  }

  public deleteSelectedClips(): number {
    if (this.state.selectedClips.length === 0) return 0;
    const count = this.state.selectedClips.length;
    const toDelete = new Set(this.state.selectedClips.map((s) => `${s.trackId}:${s.clipId}`));

    this.commitEditable((draft) => {
      for (const trk of draft.tracks) {
        trk.clips = trk.clips.filter((c) => !toDelete.has(`${trk.id}:${c.id}`));
      }
    });
    this.selectClip(null, null);
    return count;
  }

  public toggleMuteSelectedClips(): number {
    if (this.state.selectedClips.length === 0) return 0;
    const targets = new Set(this.state.selectedClips.map((s) => `${s.trackId}:${s.clipId}`));
    let anyUnmuted = false;
    for (const trk of this.state.present.tracks) {
      for (const clip of trk.clips) {
        if (targets.has(`${trk.id}:${clip.id}`) && !clip.muted) {
          anyUnmuted = true;
        }
      }
    }
    this.commitEditable((draft) => {
      for (const trk of draft.tracks) {
        for (const clip of trk.clips) {
          if (targets.has(`${trk.id}:${clip.id}`)) {
            clip.muted = anyUnmuted;
          }
        }
      }
    });
    return this.state.selectedClips.length;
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
      if (nextSolo && track.mixer.mute) {
        track.mixer.mute = false;
      }
    });
  }

  public toggleFolderMute(trackIds: string[]): void {
    const idSet = new Set(trackIds);
    const tracks = this.state.present.tracks.filter((t) => idSet.has(t.id));
    if (tracks.length === 0) return;
    const allMuted = tracks.every((t) => t.mixer.mute);
    this.commitEditable((draft) => {
      for (const trk of draft.tracks) {
        if (idSet.has(trk.id)) {
          trk.mixer.mute = !allMuted;
        }
      }
    });
  }

  public toggleFolderSolo(trackIds: string[]): void {
    const idSet = new Set(trackIds);
    const tracks = this.state.present.tracks.filter((t) => idSet.has(t.id));
    if (tracks.length === 0) return;
    const allSolo = tracks.every((t) => t.mixer.solo);
    this.commitEditable((draft) => {
      for (const trk of draft.tracks) {
        if (idSet.has(trk.id)) {
          trk.mixer.solo = !allSolo;
          if (!allSolo && trk.mixer.mute) {
            trk.mixer.mute = false;
          }
        }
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
    const start = Math.max(0, startSeconds ?? this.state.loopStartSeconds);
    const end = Math.max(start + 0.1, endSeconds ?? this.state.loopEndSeconds);
    this.state = {
      ...this.state,
      loopEnabled: enabled,
      loopStartSeconds: start,
      loopEndSeconds: Math.min(this.state.durationSeconds || end, end),
    };
    this.emit();
  }

  public setMetronome(enabled: boolean): void {
    this.state = { ...this.state, metronomeEnabled: enabled };
    this.emit();
  }

  public setSnapToGrid(enabled: boolean): void {
    this.state = {
      ...this.state,
      snapToGrid: enabled,
      gridDivision: enabled ? (this.state.gridDivision === 'off' ? '1/4' : this.state.gridDivision) : 'off',
    };
    this.emit();
  }

  public setGridDivision(division: GridDivision): void {
    this.state = {
      ...this.state,
      gridDivision: division,
      snapToGrid: division !== 'off',
    };
    this.emit();
  }

  public setGlobalSpeedRatio(ratio: number): void {
    const clamped = Number(Math.max(0.5, Math.min(2.0, ratio)).toFixed(2));
    this.state = { ...this.state, globalSpeedRatio: clamped };
    this.emit();
  }

  public setZoomLevel(zoomLevel: number): void {
    this.state = { ...this.state, zoomLevel: Number(Math.max(1, Math.min(8, zoomLevel)).toFixed(2)) };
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
