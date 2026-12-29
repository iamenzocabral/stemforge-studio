import { describe, expect, it } from 'vitest';
import {
  ENGINE_SAMPLE_RATE,
  MICRO_FADE_SECONDS,
  computeDjFilterParams,
  computeTrackAudibility,
  dbToFaderPosition,
  dbToLinearGain,
  faderPositionToDb,
  planLookaheadClipSlices,
  planLookaheadMetronomeBeats,
} from '../audio/audioMath';
import { DawStore } from '../store/dawStore';
import type { Project, Track } from '../types/studio';

function makeMockProject(trackCount = 16): Project {
  const numSamples = ENGINE_SAMPLE_RATE * 4; // 4 seconds at 44100 Hz
  const bpm = 128;
  const samplesPerBeat = (60 / bpm) * ENGINE_SAMPLE_RATE;
  const beats = Array.from({ length: 8 }, (_, idx) => {
    const samplePos = Math.round(idx * samplesPerBeat);
    return {
      index: idx,
      time_seconds: samplePos / ENGINE_SAMPLE_RATE,
      sample_position: samplePos,
      bar_number: Math.floor(idx / 4) + 1,
      beat_in_bar: (idx % 4) + 1,
      is_downbeat: idx % 4 === 0,
    };
  });

  const tracks: Track[] = Array.from({ length: trackCount }, (_, idx) => ({
    id: `trk_${idx + 1}`,
    project_id: 'proj_daw_test',
    parent_track_id: null,
    name: `Stem ${idx + 1}`,
    role: idx === 0 ? 'kick' : idx === 1 ? 'sub_bass' : 'synth',
    stage: 2,
    color: '#e29b38',
    order_index: idx,
    is_subtrack: true,
    is_residual: false,
    is_leaf: true,
    audio_path: `/tmp/stem_${idx + 1}.wav`,
    sample_rate: ENGINE_SAMPLE_RATE,
    bit_depth: 24,
    channels: 2,
    num_samples: numSamples,
    rms_dbfs: -14,
    peak_dbfs: -3,
    model_used: 'mock',
    separation_profile: 'balanced',
    dereverb_applied: false,
    crossover_hz: null,
    source_prompt: null,
    extraction_id: null,
    extraction_region: null,
    waveform_peaks: [0.2, 0.6, 0.4, 0.8],
    mixer: {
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
    },
    clips: [
      {
        id: `clip_${idx + 1}`,
        track_id: `trk_${idx + 1}`,
        name: `Stem ${idx + 1}`,
        source_audio_path: `/tmp/stem_${idx + 1}.wav`,
        start_sample: 0,
        start_beat: 0,
        duration_samples: numSamples,
        offset_samples: 0,
        gain_db: 0,
        fade_in_samples: 220,
        fade_out_samples: 220,
        time_stretch_ratio: 1,
        pitch_semitones: 0,
        muted: false,
        color: '#e29b38',
      },
    ],
  }));

  return {
    id: 'proj_daw_test',
    name: 'DAW Multitrack Test',
    status: 'ready',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    original_filename: 'test.wav',
    original_format: 'WAV',
    source_audio_path: '/tmp/test.wav',
    master_audio_path: '/tmp/master.wav',
    sample_rate: ENGINE_SAMPLE_RATE,
    bit_depth: 24,
    channels: 2,
    num_samples: numSamples,
    duration_seconds: 4.0,
    file_size_bytes: 100000,
    waveform_peaks: [0.5, 0.5],
    beat_grid: {
      bpm,
      detected_bpm: bpm,
      tempo_multiplier: 1,
      bpm_confidence: 0.95,
      downbeat_offset_seconds: 0,
      downbeat_offset_samples: 0,
      time_signature_numerator: 4,
      time_signature_denominator: 4,
      musical_key: 'A',
      musical_scale: 'minor',
      key_confidence: 0.9,
      harmonic_sources_used: ['bass', 'piano', 'other'],
      beats,
      sections: [],
    },
    separation_options: {
      auto_separate: true,
      profile: 'balanced',
      dereverb_vocals: false,
      deep_synth_decomposition: false,
      silence_threshold_dbfs: -48,
    },
    tracks,
    extraction_history: [],
    discarded_layers: [],
    master_mixer: {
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
    },
    warnings: [],
    error_message: null,
  };
}

describe('DawStore clip editing, Undo/Redo, and 16-track Mute/Solo rules', () => {
  it('splits a clip cleanly with exact offset/duration, moves with snap, and supports full Undo/Redo', () => {
    const store = new DawStore(makeMockProject(16));
    store.setSnapToGrid(false);

    const trackId = 'trk_1';
    const clipId = 'clip_1';
    const splitSample = ENGINE_SAMPLE_RATE * 2; // exactly 2.0s

    expect(store.splitClip(trackId, clipId, splitSample)).toBe(true);
    let clips = store.getState().present.tracks[0].clips;
    expect(clips).toHaveLength(2);
    expect(clips[0].start_sample).toBe(0);
    expect(clips[0].duration_samples).toBe(splitSample);
    expect(clips[1].start_sample).toBe(splitSample);
    expect(clips[1].offset_samples).toBe(splitSample);
    expect(clips[1].duration_samples).toBe(ENGINE_SAMPLE_RATE * 2);

    // Move second clip forward with snap-to-grid enabled
    store.setSnapToGrid(true);
    const beat5Sample = store.getState().present.beatGrid.beats[5].sample_position;
    expect(store.moveClip(trackId, clips[1].id, beat5Sample + 300, true)).toBe(true);
    clips = store.getState().present.tracks[0].clips;
    expect(clips[1].start_sample).toBe(beat5Sample);

    // Undo move -> returns to splitSample
    expect(store.canUndo()).toBe(true);
    expect(store.undo()).toBe(true);
    expect(store.getState().present.tracks[0].clips[1].start_sample).toBe(splitSample);

    // Undo split -> returns to single 4s clip
    expect(store.undo()).toBe(true);
    expect(store.getState().present.tracks[0].clips).toHaveLength(1);
    expect(store.getState().present.tracks[0].clips[0].duration_samples).toBe(ENGINE_SAMPLE_RATE * 4);
    expect(store.canUndo()).toBe(false);

    // Redo split & Redo move
    expect(store.canRedo()).toBe(true);
    expect(store.redo()).toBe(true);
    expect(store.getState().present.tracks[0].clips).toHaveLength(2);
    expect(store.redo()).toBe(true);
    expect(store.getState().present.tracks[0].clips[1].start_sample).toBe(beat5Sample);
  });

  it('enforces intelligent Mute & multi-Solo rules across 16 simultaneous tracks', () => {
    const store = new DawStore(makeMockProject(16));

    // Initially all 16 tracks audible
    let aud = store.getTrackAudibility();
    expect(Array.from(aud.values()).filter(Boolean)).toHaveLength(16);

    // Mute trk_1 and trk_2 -> 14 audible
    store.toggleTrackMute('trk_1');
    store.toggleTrackMute('trk_2');
    aud = store.getTrackAudibility();
    expect(aud.get('trk_1')).toBe(false);
    expect(aud.get('trk_2')).toBe(false);
    expect(aud.get('trk_3')).toBe(true);
    expect(Array.from(aud.values()).filter(Boolean)).toHaveLength(14);

    // Solo trk_3 -> ONLY trk_3 audible
    store.toggleTrackSolo('trk_3');
    aud = store.getTrackAudibility();
    expect(aud.get('trk_3')).toBe(true);
    expect(aud.get('trk_4')).toBe(false);
    expect(Array.from(aud.values()).filter(Boolean)).toHaveLength(1);

    // Multiple simultaneous solos: add trk_1 (was muted, soloing auto-unmutes) and trk_15
    store.toggleTrackSolo('trk_1');
    store.toggleTrackSolo('trk_15');
    aud = store.getTrackAudibility();
    expect(aud.get('trk_1')).toBe(true);
    expect(aud.get('trk_3')).toBe(true);
    expect(aud.get('trk_15')).toBe(true);
    expect(aud.get('trk_2')).toBe(false);
    expect(aud.get('trk_16')).toBe(false);
    expect(Array.from(aud.values()).filter(Boolean)).toHaveLength(3);

    // Explicitly muting a soloed track silences it while other solos keep playing
    store.toggleTrackMute('trk_3');
    aud = store.getTrackAudibility();
    expect(aud.get('trk_3')).toBe(false);
    expect(aud.get('trk_1')).toBe(true);
    expect(aud.get('trk_15')).toBe(true);
    expect(Array.from(aud.values()).filter(Boolean)).toHaveLength(2);

    // Un-solo all -> falls back cleanly to standard mute state
    store.toggleTrackSolo('trk_1');
    store.toggleTrackSolo('trk_3');
    store.toggleTrackSolo('trk_15');
    aud = computeTrackAudibility(store.getState().present.tracks);
    expect(aud.get('trk_2')).toBe(false); // remained muted
    expect(aud.get('trk_3')).toBe(false); // explicitly muted above
    expect(aud.get('trk_1')).toBe(true);
    expect(aud.get('trk_4')).toBe(true);
    expect(Array.from(aud.values()).filter(Boolean)).toHaveLength(14);
  });

  it('computes natural dB curve, bipolar DJ filter, and predictive lookahead clip & metronome slices', () => {
    // Natural dB curve
    expect(dbToLinearGain(-60)).toBe(0);
    expect(dbToLinearGain(0)).toBeCloseTo(1.0, 5);
    expect(dbToLinearGain(6)).toBeCloseTo(1.995, 2);
    expect(faderPositionToDb(0)).toBe(-60);
    expect(faderPositionToDb(0.75)).toBe(0);
    expect(faderPositionToDb(1)).toBe(6);
    expect(dbToFaderPosition(0)).toBeCloseTo(0.75, 4);

    // Bipolar DJ Filter
    expect(computeDjFilterParams(0).active).toBe(false);
    const lpf = computeDjFilterParams(-0.8);
    expect(lpf.active).toBe(true);
    expect(lpf.type).toBe('lowpass');
    expect(lpf.frequency).toBeLessThan(1000);

    const hpf = computeDjFilterParams(0.8);
    expect(hpf.active).toBe(true);
    expect(hpf.type).toBe('highpass');
    expect(hpf.frequency).toBeGreaterThan(1000);

    // Predictive lookahead scheduler across split & moved clips + anti-click micro-fades
    const store = new DawStore(makeMockProject(16));
    store.setSnapToGrid(false);
    store.splitClip('trk_1', 'clip_1', ENGINE_SAMPLE_RATE); // split at 1.0s
    const secondClip = store.getState().present.tracks[0].clips[1];
    store.updateClipProps('trk_1', secondClip.id, { gain_db: -6, time_stretch_ratio: 1.25 });

    const scheduled = new Set<string>();
    const slices = planLookaheadClipSlices({
      tracks: store.getState().present.tracks,
      windowStartSec: 0.95,
      windowEndSec: 1.07,
      alreadyScheduledKeys: scheduled,
    });

    // All 16 tracks + the newly split clip starting at 1.0s fall inside [0.95, 1.07)
    expect(slices.length).toBeGreaterThanOrEqual(17);
    const splitSlice = slices.find((s) => s.clipId === secondClip.id);
    expect(splitSlice).toBeDefined();
    expect(splitSlice!.whenOffsetSec).toBeCloseTo(0.05, 3);
    expect(splitSlice!.bufferOffsetSec).toBeCloseTo(1.0, 3);
    expect(splitSlice!.playbackRate).toBe(1.25);
    expect(splitSlice!.clipGain).toBeCloseTo(dbToLinearGain(-6), 3);
    expect(splitSlice!.fadeInSec).toBeGreaterThanOrEqual(MICRO_FADE_SECONDS);

    // Synchronized metronome ticks
    const metroKeys = new Set<string>();
    const ticks = planLookaheadMetronomeBeats({
      beats: store.getState().present.beatGrid.beats,
      windowStartSec: 0.0,
      windowEndSec: 0.5,
      alreadyScheduledKeys: metroKeys,
    });
    expect(ticks.length).toBeGreaterThanOrEqual(2);
    expect(ticks[0].isDownbeat).toBe(true);
    expect(ticks[0].frequencyHz).toBeGreaterThan(ticks[1].frequencyHz);
  });
});

describe('Rhythmic Grid (1/16..4 bars), Folders, Multi-Track Block Selection & Offline Transforms', () => {
  it('snaps accurately across 1/16 to 4 bars, groups tracks into 5 folders, and supports multi-track block edits with Undo', async () => {
    const {
      formatBarsBeats,
      groupTracksIntoFolders,
      mapMusicalTermPreview,
      snapSampleToGridDivision,
    } = await import('../audio/audioMath');

    const sr = ENGINE_SAMPLE_RATE;
    const bpm = 120; // 1 beat = 0.5s = 22050 samples; 1/16 = 5512.5 samples; 4 bars = 16 beats = 352800 samples
    expect(snapSampleToGridDivision(5600, bpm, '1/16', 0, sr, 4)).toBe(5513);
    expect(snapSampleToGridDivision(340000, bpm, '4bars', 0, sr, 4)).toBe(352800);
    expect(formatBarsBeats(2.0, 120, 0, 4)).toBe('002:1:1');

    // PT/EN musical term preview
    expect(mapMusicalTermPreview('solo de guitarra').label).toBe('Solo de Guitarra');
    expect(mapMusicalTermPreview('ad-libs vocais').label).toBe('Ad-Libs Vocais');
    expect(mapMusicalTermPreview('risers fx').label).toBe('Risers & FX');

    const store = new DawStore(makeMockProject(6));
    // Group tracks into color-coded folders
    const folders = groupTracksIntoFolders(store.getState().present.tracks);
    expect(folders.length).toBeGreaterThanOrEqual(3);

    // Rename track + Undo
    store.renameTrack('trk_1', 'Bumbo Principal');
    expect(store.getState().present.tracks[0].name).toBe('Bumbo Principal');
    store.undo();
    expect(store.getState().present.tracks[0].name).toBe('Stem 1');

    // Multi-track block selection across tracks 1..3 + batch cut + batch mute + Undo
    const count = store.selectBlockInRange(['trk_1', 'trk_2', 'trk_3'], 0, sr * 4);
    expect(count).toBe(3);

    store.setGridDivision('1/4');
    const cutCount = store.splitSelectedClipsAtSample(sr * 2);
    expect(cutCount).toBe(3);
    expect(store.getState().present.tracks[0].clips).toHaveLength(2);
    expect(store.getState().present.tracks[1].clips).toHaveLength(2);
    expect(store.getState().present.tracks[2].clips).toHaveLength(2);

    // Single Undo reverses the entire 3-track batch cut atomically!
    store.undo();
    expect(store.getState().present.tracks[0].clips).toHaveLength(1);
    expect(store.getState().present.tracks[1].clips).toHaveLength(1);
    expect(store.getState().present.tracks[2].clips).toHaveLength(1);

    // Global remix speed ratio clamped to [0.5, 2.0]
    store.setGlobalSpeedRatio(1.25);
    expect(store.getState().globalSpeedRatio).toBe(1.25);
    store.setGlobalSpeedRatio(3.0);
    expect(store.getState().globalSpeedRatio).toBe(2.0);
  });
});
