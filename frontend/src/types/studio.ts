/** TypeScript domain contracts mirroring backend/app/models/domain.py */

export type ProjectStatus = 'queued' | 'processing' | 'ready' | 'error';

export type SeparationProfile = 'fast' | 'balanced' | 'maximum';

export type JobStage =
  | 'queued'
  | 'validating'
  | 'standardizing'
  | 'analyzing'
  | 'stage1_macro'
  | 'stage2_sub'
  | 'stage3_text'
  | 'extracting'
  | 'separating'
  | 'rendering'
  | 'finalizing'
  | 'completed'
  | 'failed';

export type ExportMode = 'full_mix' | 'loop_region' | 'stems_zip';
export type ExportFormat = 'wav24' | 'flac' | 'mp3_320';

export type TrackRole =
  | 'master'
  | 'vocals'
  | 'drums'
  | 'bass'
  | 'guitar'
  | 'piano'
  | 'other'
  | 'lead_vocals'
  | 'backing_vocals'
  | 'kick'
  | 'snare'
  | 'hihat'
  | 'toms'
  | 'cymbals_percussion'
  | 'drums_residual'
  | 'sub_bass'
  | 'mid_bass'
  | 'synth'
  | 'lead_synth'
  | 'pad'
  | 'arpeggio'
  | 'strings'
  | 'brass'
  | 'fx'
  | 'percussion'
  | 'residual'
  | 'custom';

export type WarningSeverity = 'info' | 'warning' | 'error';

export interface SystemWarning {
  code: string;
  severity: WarningSeverity;
  title: string;
  message: string;
  suggestion?: string | null;
}

export interface MixerChannelState {
  volume_db: number;
  pan: number;
  mute: boolean;
  solo: boolean;
  eq_low_db: number;
  eq_mid_db: number;
  eq_high_db: number;
  dj_filter: number;
  high_pass_hz?: number | null;
  low_pass_hz?: number | null;
  send_reverb: number;
  send_delay: number;
  phase_invert: boolean;
}

export interface BeatMarker {
  index: number;
  time_seconds: number;
  sample_position: number;
  bar_number: number;
  beat_in_bar: number;
  is_downbeat: boolean;
}

export type SectionType = 'intro' | 'verse' | 'chorus' | 'drop' | 'bridge' | 'outro';

export interface SongSection {
  id: string;
  label: string;
  section_type: SectionType;
  start_seconds: number;
  end_seconds: number;
  start_sample: number;
  end_sample: number;
  start_bar: number;
  end_bar: number;
  energy_db: number;
  color: string;
}

export interface BeatGrid {
  bpm: number;
  detected_bpm: number;
  tempo_multiplier: number;
  bpm_confidence: number;
  downbeat_offset_seconds: number;
  downbeat_offset_samples: number;
  time_signature_numerator: number;
  time_signature_denominator: number;
  musical_key: string;
  musical_scale: string;
  key_confidence: number;
  harmonic_sources_used: string[];
  beats: BeatMarker[];
  sections: SongSection[];
}

export interface WaveformPeaksPyramid {
  track_id: string;
  num_samples: number;
  sample_rate: number;
  overview: number[];
  medium: number[];
  detail: number[];
}

export interface BeatGridUpdateRequest {
  bpm?: number;
  tempo_multiplier?: number;
  downbeat_offset_seconds?: number;
  time_signature_numerator?: number;
  musical_key?: string;
  musical_scale?: string;
}

export type GridDivision =
  | 'off'
  | '1/16'
  | '1/8'
  | '1/4'
  | '1/2'
  | '1bar'
  | '2bars'
  | '4bars';

export type TrackFolderId = 'vocals' | 'drums' | 'bass' | 'synths' | 'fx';

export interface TimelineClip {
  id: string;
  track_id: string;
  name: string;
  source_audio_path: string;
  start_sample: number;
  start_beat: number;
  duration_samples: number;
  offset_samples: number;
  gain_db: number;
  fade_in_samples: number;
  fade_out_samples: number;
  time_stretch_ratio: number;
  pitch_semitones: number;
  reversed?: boolean;
  processed_cache_key?: string | null;
  processed_stream_url?: string | null;
  muted: boolean;
  color: string;
}

export interface TransformAudioRequest {
  scope: 'clip' | 'track' | 'remix';
  track_id?: string;
  clip_id?: string;
  pitch_semitones: number;
  speed_ratio: number;
  reversed: boolean;
  offset_samples?: number;
  duration_samples?: number;
}

export interface TransformAudioResponse {
  cache_key: string;
  cached: boolean;
  engine_used: string;
  stream_url: string;
  audio_path: string;
  sample_rate: number;
  bit_depth: number;
  channels: number;
  num_samples: number;
  duration_seconds: number;
  pitch_semitones: number;
  speed_ratio: number;
  reversed: boolean;
  waveform_peaks: number[];
}

export interface ExtractionRegion {
  start_sample: number;
  end_sample: number;
  start_seconds: number;
  end_seconds: number;
}

export interface ExtractionBackupRecord {
  extraction_id: string;
  project_id: string;
  source_track_id: string;
  extracted_track_id: string;
  prompt: string;
  backup_audio_path: string;
  source_previous_rms_dbfs: number;
  source_previous_peak_dbfs: number;
  source_previous_peaks: number[];
  region?: ExtractionRegion | null;
  created_at: string;
}

export interface DiscardedLayerRecord {
  prompt: string;
  label: string;
  rms_dbfs: number;
  threshold_dbfs: number;
  reason: string;
}

export interface SeparationOptions {
  auto_separate: boolean;
  profile: SeparationProfile;
  dereverb_vocals: boolean;
  deep_synth_decomposition: boolean;
  silence_threshold_dbfs: number;
}

export interface Track {
  id: string;
  project_id: string;
  parent_track_id?: string | null;
  name: string;
  role: TrackRole;
  stage: number;
  color: string;
  order_index: number;
  is_subtrack: boolean;
  is_residual: boolean;
  is_leaf: boolean;
  audio_path?: string | null;
  sample_rate: number;
  bit_depth: number;
  channels: number;
  num_samples: number;
  rms_dbfs: number;
  peak_dbfs: number;
  model_used?: string | null;
  separation_profile?: SeparationProfile | null;
  dereverb_applied: boolean;
  crossover_hz?: number | null;
  source_prompt?: string | null;
  extraction_id?: string | null;
  extraction_region?: ExtractionRegion | null;
  waveform_peaks: number[];
  mixer: MixerChannelState;
  clips: TimelineClip[];
}

export interface ProjectSummary {
  id: string;
  name: string;
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
  original_filename: string;
  original_format: string;
  sample_rate: number;
  bit_depth: number;
  channels: number;
  num_samples: number;
  duration_seconds: number;
  file_size_bytes: number;
  bpm: number;
  musical_key: string;
  musical_scale: string;
  track_count: number;
  leaf_track_count: number;
  separation_profile: SeparationProfile;
  deep_synth_decomposition: boolean;
  dereverb_vocals: boolean;
  waveform_peaks: number[];
  warnings: SystemWarning[];
  error_message?: string | null;
}

export interface Project
  extends Omit<
    ProjectSummary,
    'bpm' | 'musical_key' | 'musical_scale' | 'track_count' | 'leaf_track_count' | 'separation_profile' | 'deep_synth_decomposition' | 'dereverb_vocals'
  > {
  source_audio_path: string;
  master_audio_path?: string | null;
  beat_grid: BeatGrid;
  separation_options: SeparationOptions;
  tracks: Track[];
  extraction_history: ExtractionBackupRecord[];
  discarded_layers: DiscardedLayerRecord[];
  master_mixer: MixerChannelState;
}

export interface SystemHealth {
  status: string;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  ffmpeg_path?: string | null;
  ffprobe_path?: string | null;
  compute_device: string;
  compute_device_label: string;
  mock_ai_mode: boolean;
  supported_formats: string[];
  warnings: SystemWarning[];
}

export interface UploadResponse {
  project: Project;
  job_id: string;
  warnings: SystemWarning[];
}

export interface ExtractLayerRequest {
  prompt: string;
  label?: string;
  source_track_id?: string;
  start_seconds?: number;
  end_seconds?: number;
  discard_if_silent?: boolean;
  silence_threshold_dbfs?: number;
}

export interface AsyncJobResponse {
  job_id: string;
  project_id: string;
  status: string;
  message: string;
  extraction_id?: string | null;
}

export interface UndoExtractionResponse {
  project: Project;
  undone_extraction_id: string;
  restored_track_id: string;
  removed_track_id: string;
  message: string;
}

export interface ExportRequest {
  mode: ExportMode;
  format: ExportFormat;
  loop_start_seconds?: number;
  loop_end_seconds?: number;
  global_speed_ratio?: number;
  tracks?: Track[];
  master_mixer?: MixerChannelState;
  beat_grid?: BeatGrid;
}

export interface ExportResult {
  export_id: string;
  project_id: string;
  mode: ExportMode;
  format: ExportFormat;
  status: string;
  filename: string;
  file_path: string;
  download_url: string;
  media_type: string;
  file_size_bytes: number;
  sample_rate: number;
  bit_depth: number;
  channels: number;
  num_samples: number;
  duration_seconds: number;
  sample_peak_dbfs: number;
  true_peak_dbtp: number;
  rms_dbfs: number;
  exported_tracks: string[];
  created_at: string;
  error_message?: string | null;
}

export interface ExportStartResponse {
  export_id: string;
  job_id: string;
  project_id: string;
  status: string;
  message: string;
}

export interface JobProgressEvent {
  type: 'job_progress';
  project_id: string;
  job_id: string;
  stage: JobStage;
  stage_label: string;
  progress: number;
  status: ProjectStatus;
  message: string;
  warnings: SystemWarning[];
  project?: ProjectSummary | null;
  export_result?: ExportResult | null;
  timestamp: string;
}

export interface SystemStatusSocketEvent {
  type: 'system_status';
  health: SystemHealth;
  project_id?: string;
}

export type StudioSocketEvent =
  | JobProgressEvent
  | SystemStatusSocketEvent
  | { type: 'pong' };
