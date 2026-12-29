/** TypeScript domain contracts mirroring backend/app/models/domain.py */

export type ProjectStatus = 'queued' | 'processing' | 'ready' | 'error';

export type JobStage =
  | 'queued'
  | 'validating'
  | 'standardizing'
  | 'analyzing'
  | 'separating'
  | 'finalizing'
  | 'completed'
  | 'failed';

export type TrackRole =
  | 'master'
  | 'vocals'
  | 'lead_vocals'
  | 'backing_vocals'
  | 'drums'
  | 'kick'
  | 'snare'
  | 'hihat'
  | 'percussion'
  | 'bass'
  | 'other'
  | 'guitar'
  | 'piano'
  | 'synth'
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

export interface BeatGrid {
  bpm: number;
  bpm_confidence: number;
  time_signature_numerator: number;
  time_signature_denominator: number;
  musical_key: string;
  musical_scale: string;
  key_confidence: number;
  beats: BeatMarker[];
}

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
  muted: boolean;
  color: string;
}

export interface Track {
  id: string;
  project_id: string;
  parent_track_id?: string | null;
  name: string;
  role: TrackRole;
  color: string;
  order_index: number;
  is_subtrack: boolean;
  audio_path?: string | null;
  sample_rate: number;
  bit_depth: number;
  channels: number;
  num_samples: number;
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
  waveform_peaks: number[];
  warnings: SystemWarning[];
  error_message?: string | null;
}

export interface Project extends Omit<ProjectSummary, 'bpm' | 'musical_key' | 'musical_scale' | 'track_count'> {
  source_audio_path: string;
  master_audio_path?: string | null;
  beat_grid: BeatGrid;
  tracks: Track[];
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
