import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { MultitrackEngine, type EngineFrameTelemetry } from '../audio/MultitrackEngine';
import {
  GRID_DIVISIONS,
  computeDjFilterParams,
  dbToFaderPosition,
  faderPositionToDb,
  formatBarsBeats,
  groupTracksIntoFolders,
  snapSampleToGridDivision,
} from '../audio/audioMath';
import {
  extractLayerOnDemand,
  fetchProject,
  fetchTrackPeaks,
  saveDawSession,
  transformProjectAudio,
  undoExtraction,
  updateBeatGrid,
} from '../services/api';
import { DawStore, useDawStore } from '../store/dawStore';
import type {
  GridDivision,
  JobProgressEvent,
  Project,
  SongSection,
  TimelineClip,
  Track,
  TrackFolderId,
  WaveformPeaksPyramid,
} from '../types/studio';
import { ExportModal } from './ExportModal';
import { ExtractionModal, type ExtractionModalSubmit } from './ExtractionModal';

interface DawWorkspaceProps {
  projectId: string;
  refreshToken: number;
  latestJobEvent: JobProgressEvent | null;
  onBack: () => void;
}

type TimelineTool = 'select' | 'cut' | 'block';
type BottomDockTab = 'mixer' | 'inspector';

type DragOperation =
  | {
      kind: 'move-clip';
      trackId: string;
      clipId: string;
      startClientX: number;
      initialStartSample: number;
      laneWidthPx: number;
      multiMove: boolean;
    }
  | {
      kind: 'trim-left' | 'trim-right';
      trackId: string;
      clipId: string;
      startClientX: number;
      initialStartSample: number;
      initialOffsetSample: number;
      initialDurationSample: number;
      laneWidthPx: number;
    }
  | {
      kind: 'fade-in' | 'fade-out';
      trackId: string;
      clipId: string;
      startClientX: number;
      initialFadeSamples: number;
      clipDurationSamples: number;
      laneWidthPx: number;
    }
  | {
      kind: 'loop-left' | 'loop-right' | 'loop-move';
      startClientX: number;
      initialLoopStart: number;
      initialLoopEnd: number;
      rulerWidthPx: number;
    }
  | {
      kind: 'block-marquee';
      startTrackIdx: number;
      currentTrackIdx: number;
      startSample: number;
      currentSample: number;
      laneRect: DOMRect;
    };

function formatTimecode(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00.00';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  const hundredths = Math.floor((seconds - Math.floor(seconds)) * 100);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(hundredths).padStart(2, '0')}`;
}

function formatDjFilterLabel(val: number): string {
  const cfg = computeDjFilterParams(val);
  if (!cfg.active) return 'BYPASS';
  const freqStr =
    cfg.frequency >= 1000 ? `${(cfg.frequency / 1000).toFixed(1)}k` : `${cfg.frequency}`;
  return cfg.type === 'lowpass' ? `LPF ${freqStr}Hz` : `HPF ${freqStr}Hz`;
}

export function DawWorkspace({ projectId, refreshToken, latestJobEvent, onBack }: DawWorkspaceProps) {
  const storeRef = useRef<DawStore | null>(null);
  if (!storeRef.current) {
    storeRef.current = new DawStore();
  }
  const store = storeRef.current;
  const daw = useDawStore(store);

  const engineRef = useRef<MultitrackEngine | null>(null);
  const [loadingProject, setLoadingProject] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadedAudioCount, setLoadedAudioCount] = useState(0);
  const [totalAudioCount, setTotalAudioCount] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [activeTool, setActiveTool] = useState<TimelineTool>('select');
  const [bottomTab, setBottomTab] = useState<BottomDockTab>('mixer');
  const [collapsedFolders, setCollapsedFolders] = useState<Record<TrackFolderId, boolean>>({
    vocals: false,
    drums: false,
    bass: false,
    synths: false,
    fx: false,
  });
  const [editingTrackId, setEditingTrackId] = useState<string | null>(null);
  const [editingTrackName, setEditingTrackName] = useState('');

  const [peaksByTrack, setPeaksByTrack] = useState<Record<string, WaveformPeaksPyramid>>({});
  const [manualBpmInput, setManualBpmInput] = useState('120');
  const [manualOffsetMs, setManualOffsetMs] = useState('0');
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  // Interactive Extraction & Export Modals
  const [extractModalOpen, setExtractModalOpen] = useState(false);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [extractInitialSourceId, setExtractInitialSourceId] = useState<string | null>(null);
  const [extractBusy, setExtractBusy] = useState(false);
  const [extractFeedback, setExtractFeedback] = useState<string | null>(null);

  // Offline cached clip/remix pitch, speed & reverse transform state
  const [transformBusy, setTransformBusy] = useState(false);
  const [transformStatus, setTransformStatus] = useState<string | null>(null);
  const [clipPitchDraft, setClipPitchDraft] = useState(0);
  const [clipSpeedDraft, setClipSpeedDraft] = useState(1.0);
  const [clipRevDraft, setClipRevDraft] = useState(false);

  // Marquee preview rectangle for multi-track block selection
  const [marqueeBox, setMarqueeBox] = useState<{
    startTrackIdx: number;
    endTrackIdx: number;
    startPct: number;
    endPct: number;
  } | null>(null);

  // Direct 60 fps DOM refs for meters and dual time displays
  const trackMeterFillRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const mixerMeterFillRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const masterMeterFillRef = useRef<HTMLDivElement | null>(null);
  const masterClipLedRef = useRef<HTMLSpanElement | null>(null);
  const playheadRef = useRef<HTMLDivElement | null>(null);
  const timecodeMinRef = useRef<HTMLSpanElement | null>(null);
  const timecodeBarRef = useRef<HTMLSpanElement | null>(null);
  const lastUiSyncRef = useRef(0);
  const dragOpRef = useRef<DragOperation | null>(null);
  const initialRefreshRef = useRef(refreshToken);

  const applyTelemetryToDom = useCallback(
    (tel: EngineFrameTelemetry) => {
      const st = store.getState();
      const dur = st.durationSeconds || 1;
      const pct = Math.max(0, Math.min(100, (tel.playheadSeconds / dur) * 100));
      if (playheadRef.current) {
        playheadRef.current.style.left = `${pct}%`;
      }
      if (timecodeMinRef.current) {
        timecodeMinRef.current.textContent = formatTimecode(tel.playheadSeconds);
      }
      if (timecodeBarRef.current) {
        timecodeBarRef.current.textContent = formatBarsBeats(
          tel.playheadSeconds,
          st.present.beatGrid.bpm,
          st.present.beatGrid.downbeat_offset_seconds,
          st.present.beatGrid.time_signature_numerator,
        );
      }

      for (const [trkId, reading] of Object.entries(tel.trackMeters)) {
        const levelPct = Math.round(Math.min(100, reading.rms * 100));
        const hFill = trackMeterFillRefs.current[trkId];
        if (hFill) hFill.style.width = `${levelPct}%`;
        const vFill = mixerMeterFillRefs.current[trkId];
        if (vFill) vFill.style.height = `${levelPct}%`;
      }

      if (masterMeterFillRef.current) {
        const masterPct = Math.round(Math.min(100, tel.masterMeter.rms * 100));
        masterMeterFillRef.current.style.height = `${masterPct}%`;
      }
      if (masterClipLedRef.current) {
        masterClipLedRef.current.classList.toggle('led--red', tel.masterMeter.clipping);
        masterClipLedRef.current.classList.toggle('led--green', !tel.masterMeter.clipping);
      }

      const now = performance.now();
      if (now - lastUiSyncRef.current > 120 || !tel.isPlaying) {
        lastUiSyncRef.current = now;
        setPlayheadSec(tel.playheadSeconds);
        setIsPlaying(tel.isPlaying);
      }
    },
    [store],
  );

  // Initial load of project, peaks, and Web Audio multitrack buffers
  useEffect(() => {
    let active = true;
    const engine = new MultitrackEngine();
    engineRef.current = engine;
    engine.setTelemetryListener(applyTelemetryToDom);

    setLoadingProject(true);
    setLoadError(null);

    void fetchProject(projectId)
      .then(async (project: Project) => {
        if (!active) return;
        store.loadProject(project);
        setManualBpmInput(project.beat_grid.bpm.toFixed(1));
        setManualOffsetMs(String(Math.round((project.beat_grid.downbeat_offset_seconds || 0) * 1000)));
        setLoadingProject(false);

        const activeTracks = store.getState().present.tracks;
        setTotalAudioCount(activeTracks.length);

        void Promise.all(
          activeTracks.map(async (trk) => {
            try {
              const pyr = await fetchTrackPeaks(project.id, trk.id);
              if (active) {
                setPeaksByTrack((prev) => ({ ...prev, [trk.id]: pyr }));
              }
            } catch {
              // fallback to embedded overview peaks
            }
          }),
        );

        await engine.loadProjectTracks(
          project.id,
          activeTracks,
          project.duration_seconds,
          (loaded, total) => {
            if (active) {
              setLoadedAudioCount(loaded);
              setTotalAudioCount(total);
            }
          },
        );

        // Also preload any already-cached offline transformed clips
        for (const trk of activeTracks) {
          for (const clip of trk.clips) {
            if (clip.processed_cache_key && clip.processed_stream_url) {
              void engine.loadTransformedBuffer(clip.processed_cache_key, clip.processed_stream_url);
            }
          }
        }

        if (active) {
          const st = store.getState();
          engine.updateSessionData(
            st.present.tracks,
            st.present.beatGrid.beats,
            st.present.masterMixer,
            st.durationSeconds,
          );
          engine.setLoopRegion(st.loopEnabled, st.loopStartSeconds, st.loopEndSeconds);
          engine.setMetronome(st.metronomeEnabled);
          engine.setGlobalSpeedRatio(st.globalSpeedRatio);
        }
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : 'Falha ao carregar projeto na DAW.');
        setLoadingProject(false);
      });

    return () => {
      active = false;
      engine.setTelemetryListener(null);
      engine.dispose();
      engineRef.current = null;
    };
  }, [projectId, store, applyTelemetryToDom]);

  // Background refresh when a Stage 3 extraction or Undo finishes via WebSocket — WITHOUT stopping playback!
  useEffect(() => {
    if (refreshToken === initialRefreshRef.current) return;
    initialRefreshRef.current = refreshToken;
    let active = true;

    void fetchProject(projectId)
      .then(async (updated: Project) => {
        if (!active) return;
        const { addedTrackIds, updatedTrackIds } = store.mergeBackendProject(updated);
        const engine = engineRef.current;
        const toReload = [...addedTrackIds, ...updatedTrackIds];
        if (engine && toReload.length > 0) {
          await Promise.all(
            toReload.map(async (tid) => {
              await engine.reloadTrackBuffer(projectId, tid);
              try {
                const pyr = await fetchTrackPeaks(projectId, tid);
                if (active) setPeaksByTrack((prev) => ({ ...prev, [tid]: pyr }));
              } catch {
                // ignore
              }
            }),
          );
        }
        if (active && addedTrackIds.length > 0) {
          setExtractBusy(false);
          setExtractFeedback('Nova camada extraída e adicionada à timeline sem interromper a reprodução.');
          setStatusBanner('Nova camada extraída em segundo plano e residual atualizado.');
        } else if (active) {
          setExtractBusy(false);
        }
      })
      .catch(() => {
        if (active) setExtractBusy(false);
      });

    return () => {
      active = false;
    };
  }, [refreshToken, projectId, store]);

  // Sync DAW store state to Web Audio engine
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    engine.updateSessionData(
      daw.present.tracks,
      daw.present.beatGrid.beats,
      daw.present.masterMixer,
      daw.durationSeconds,
    );
    engine.setLoopRegion(daw.loopEnabled, daw.loopStartSeconds, daw.loopEndSeconds);
    engine.setMetronome(daw.metronomeEnabled);
    engine.setGlobalSpeedRatio(daw.globalSpeedRatio);
  }, [
    daw.present.tracks,
    daw.present.beatGrid,
    daw.present.masterMixer,
    daw.durationSeconds,
    daw.loopEnabled,
    daw.loopStartSeconds,
    daw.loopEndSeconds,
    daw.metronomeEnabled,
    daw.globalSpeedRatio,
  ]);

  const audibilityMap = useMemo(() => store.getTrackAudibility(), [daw.present.tracks, store]);
  const anySoloActive = useMemo(
    () => daw.present.tracks.some((t) => t.mixer.solo),
    [daw.present.tracks],
  );
  const folderGroups = useMemo(
    () => groupTracksIntoFolders(daw.present.tracks),
    [daw.present.tracks],
  );
  const visibleTracks = useMemo(
    () => folderGroups.flatMap((g) => (collapsedFolders[g.id] ? [] : g.tracks)),
    [folderGroups, collapsedFolders],
  );

  const selectedTrack = useMemo(
    () => daw.present.tracks.find((t) => t.id === daw.selectedTrackId) ?? null,
    [daw.present.tracks, daw.selectedTrackId],
  );
  const selectedClip = useMemo(
    () => selectedTrack?.clips.find((c) => c.id === daw.selectedClipId) ?? null,
    [selectedTrack, daw.selectedClipId],
  );

  // Keep Inspector offline transform drafts synced with selected clip
  useEffect(() => {
    if (!selectedClip) return;
    setClipPitchDraft(selectedClip.pitch_semitones ?? 0);
    setClipSpeedDraft(selectedClip.time_stretch_ratio ?? 1.0);
    setClipRevDraft(Boolean(selectedClip.reversed));
    setTransformStatus(null);
  }, [selectedClip?.id, selectedClip?.pitch_semitones, selectedClip?.time_stretch_ratio, selectedClip?.reversed]);

  const selectedClipKeySet = useMemo(
    () => new Set(daw.selectedClips.map((s) => `${s.trackId}:${s.clipId}`)),
    [daw.selectedClips],
  );

  const handleTogglePlay = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (isPlaying) {
      engine.pause();
    } else {
      void engine.play();
    }
  }, [isPlaying]);

  const handleStop = useCallback(() => {
    engineRef.current?.stop();
  }, []);

  const handleRewindStart = useCallback(() => {
    setPlayheadSec(0);
    engineRef.current?.seek(0);
  }, []);

  const handleSeek = useCallback(
    (seconds: number) => {
      const clamped = Math.max(0, Math.min(daw.durationSeconds, seconds));
      setPlayheadSec(clamped);
      engineRef.current?.seek(clamped);
    },
    [daw.durationSeconds],
  );

  const handleCutAtPlayhead = useCallback(() => {
    const sample = Math.round(playheadSec * daw.sampleRate);
    const cutCount = store.splitSelectedClipsAtSample(sample);
    setStatusBanner(
      cutCount > 0
        ? `${cutCount} clip(s) cortado(s) no beat em ${formatTimecode(playheadSec)}.`
        : 'Posicione o playhead dentro de um clip selecionado para cortar.',
    );
  }, [playheadSec, daw.sampleRate, store]);

  const handleTransformClip = useCallback(
    async (
      track: Track,
      clip: TimelineClip,
      opts: { pitch: number; speed: number; reversed: boolean },
    ) => {
      if (!daw.projectId) return;
      setTransformBusy(true);
      setTransformStatus(null);
      try {
        const res = await transformProjectAudio(daw.projectId, {
          scope: 'clip',
          track_id: track.id,
          clip_id: clip.id,
          pitch_semitones: opts.pitch,
          speed_ratio: opts.speed,
          reversed: opts.reversed,
          offset_samples: clip.offset_samples,
          duration_samples: clip.duration_samples,
        });
        await engineRef.current?.loadTransformedBuffer(res.cache_key, res.stream_url);
        store.applyClipTransform(track.id, clip.id, res);
        setTransformStatus(
          `${res.cached ? 'Cache instantâneo' : `Processado (${res.engine_used})`}: ${opts.pitch >= 0 ? `+${opts.pitch}` : opts.pitch} st · ${opts.speed.toFixed(2)}x${opts.reversed ? ' · Reverso' : ''}.`,
        );
      } catch (err) {
        setTransformStatus(err instanceof Error ? err.message : 'Erro ao processar clip offline.');
      } finally {
        setTransformBusy(false);
      }
    },
    [daw.projectId, store],
  );

  const handleTransformWholeRemix = useCallback(async () => {
    if (!daw.projectId) return;
    setTransformBusy(true);
    setStatusBanner(null);
    try {
      const res = await transformProjectAudio(daw.projectId, {
        scope: 'remix',
        pitch_semitones: clipPitchDraft,
        speed_ratio: daw.globalSpeedRatio,
        reversed: clipRevDraft,
      });
      setStatusBanner(
        `Remix inteiro processado em cache (${res.cached ? 'cache hit' : res.engine_used}): ${res.speed_ratio.toFixed(2)}x · ${res.pitch_semitones} st${res.reversed ? ' · Reverso' : ''} (${res.num_samples.toLocaleString('pt-BR')} samples).`,
      );
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : 'Falha ao processar remix inteiro.');
    } finally {
      setTransformBusy(false);
    }
  }, [daw.projectId, daw.globalSpeedRatio, clipPitchDraft, clipRevDraft]);

  const handleQuickReverseSelected = useCallback(() => {
    if (!selectedTrack || !selectedClip) return;
    const nextRev = !Boolean(selectedClip.reversed);
    setClipRevDraft(nextRev);
    void handleTransformClip(selectedTrack, selectedClip, {
      pitch: selectedClip.pitch_semitones ?? 0,
      speed: selectedClip.time_stretch_ratio ?? 1.0,
      reversed: nextRev,
    });
  }, [selectedTrack, selectedClip, handleTransformClip]);

  // Complete DAW Keyboard Shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')) {
        return;
      }
      const key = e.key.toLowerCase();

      if (e.code === 'Space') {
        e.preventDefault();
        if (e.shiftKey) {
          handleStop();
        } else {
          handleTogglePlay();
        }
      } else if (e.key === 'Home' || e.key === '0') {
        e.preventDefault();
        handleRewindStart();
      } else if (key === 'l' && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        store.setLoop(!daw.loopEnabled);
      } else if (key === 'm' && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
        e.preventDefault();
        store.setMetronome(!daw.metronomeEnabled);
      } else if (key === 'm' && e.shiftKey) {
        e.preventDefault();
        store.toggleMuteSelectedClips();
      } else if (key === 'v' && !e.ctrlKey && !e.metaKey) {
        setActiveTool('select');
      } else if (key === 'c' && !e.ctrlKey && !e.metaKey) {
        if (activeTool === 'cut') {
          handleCutAtPlayhead();
        } else {
          setActiveTool('cut');
        }
      } else if (key === 'b' && !e.ctrlKey && !e.metaKey) {
        setActiveTool('block');
      } else if (key === 'r' && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        handleQuickReverseSelected();
      } else if ((e.ctrlKey || e.metaKey) && key === 'd') {
        e.preventDefault();
        store.duplicateSelectedClips();
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        store.deleteSelectedClips();
      } else if ((e.ctrlKey || e.metaKey) && key === 'z') {
        e.preventDefault();
        if (e.shiftKey) store.redo();
        else store.undo();
      } else if ((e.ctrlKey || e.metaKey) && key === 'y') {
        e.preventDefault();
        store.redo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    activeTool,
    daw.loopEnabled,
    daw.metronomeEnabled,
    handleCutAtPlayhead,
    handleQuickReverseSelected,
    handleRewindStart,
    handleStop,
    handleTogglePlay,
    store,
  ]);

  // Global pointer drag handler for clips, trim borders, fade handles, loop bar, and multi-track block marquee
  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      const op = dragOpRef.current;
      if (!op) return;

      const st = store.getState();
      const totalSamples = Math.max(1, st.numSamples);
      const durSec = Math.max(0.1, st.durationSeconds);

      if (op.kind === 'move-clip') {
        const dx = e.clientX - op.startClientX;
        const deltaSamples = Math.round((dx / Math.max(1, op.laneWidthPx)) * totalSamples);
        if (op.multiMove) {
          // Preview delta via primary clip difference
          const primary = st.present.tracks
            .find((t) => t.id === op.trackId)
            ?.clips.find((c) => c.id === op.clipId);
          if (primary) {
            const targetStart = Math.max(0, op.initialStartSample + deltaSamples);
            const stepDelta = targetStart - primary.start_sample;
            if (Math.abs(stepDelta) > 128) {
              store.moveSelectedClips(stepDelta);
            }
          }
        } else {
          store.moveClip(op.trackId, op.clipId, op.initialStartSample + deltaSamples);
        }
      } else if (op.kind === 'trim-left') {
        const dx = e.clientX - op.startClientX;
        const deltaSamples = Math.round((dx / Math.max(1, op.laneWidthPx)) * totalSamples);
        const clampedDelta = Math.max(
          -op.initialOffsetSample,
          Math.min(op.initialDurationSample - 512, deltaSamples),
        );
        store.trimClip(
          op.trackId,
          op.clipId,
          {
            startSample: Math.max(0, op.initialStartSample + clampedDelta),
            offsetSamples: Math.max(0, op.initialOffsetSample + clampedDelta),
            durationSamples: Math.max(512, op.initialDurationSample - clampedDelta),
          },
          false,
        );
      } else if (op.kind === 'trim-right') {
        const dx = e.clientX - op.startClientX;
        const deltaSamples = Math.round((dx / Math.max(1, op.laneWidthPx)) * totalSamples);
        const maxDur = Math.max(512, totalSamples - op.initialOffsetSample);
        const nextDur = Math.max(512, Math.min(maxDur, op.initialDurationSample + deltaSamples));
        store.trimClip(op.trackId, op.clipId, { durationSamples: nextDur }, false);
      } else if (op.kind === 'fade-in' || op.kind === 'fade-out') {
        const dx = e.clientX - op.startClientX;
        const deltaSamples = Math.round((dx / Math.max(1, op.laneWidthPx)) * totalSamples);
        const signed = op.kind === 'fade-in' ? deltaSamples : -deltaSamples;
        const nextFade = Math.max(
          0,
          Math.min(Math.floor(op.clipDurationSamples * 0.48), op.initialFadeSamples + signed),
        );
        store.updateClipProps(
          op.trackId,
          op.clipId,
          op.kind === 'fade-in' ? { fade_in_samples: nextFade } : { fade_out_samples: nextFade },
          false,
        );
      } else if (op.kind === 'loop-left' || op.kind === 'loop-right' || op.kind === 'loop-move') {
        const dx = e.clientX - op.startClientX;
        const deltaSec = (dx / Math.max(1, op.rulerWidthPx)) * durSec;
        const snapSec = (s: number) => {
          if (st.gridDivision === 'off') return Math.max(0, Math.min(durSec, s));
          const snappedSamples = snapSampleToGridDivision(
            s * st.sampleRate,
            st.present.beatGrid.bpm,
            st.gridDivision,
            st.present.beatGrid.downbeat_offset_samples,
            st.sampleRate,
            st.present.beatGrid.time_signature_numerator,
          );
          return Math.max(0, Math.min(durSec, snappedSamples / st.sampleRate));
        };
        if (op.kind === 'loop-left') {
          const nextStart = Math.min(op.initialLoopEnd - 0.15, snapSec(op.initialLoopStart + deltaSec));
          store.setLoop(true, Math.max(0, nextStart), op.initialLoopEnd);
        } else if (op.kind === 'loop-right') {
          const nextEnd = Math.max(op.initialLoopStart + 0.15, snapSec(op.initialLoopEnd + deltaSec));
          store.setLoop(true, op.initialLoopStart, Math.min(durSec, nextEnd));
        } else {
          const len = op.initialLoopEnd - op.initialLoopStart;
          const nextStart = Math.max(0, Math.min(durSec - len, snapSec(op.initialLoopStart + deltaSec)));
          store.setLoop(true, nextStart, Math.min(durSec, nextStart + len));
        }
      } else if (op.kind === 'block-marquee') {
        const ratioX = Math.max(0, Math.min(1, (e.clientX - op.laneRect.left) / Math.max(1, op.laneRect.width)));
        const curSample = Math.round(ratioX * totalSamples);
        const rowHeight = 56;
        const relRow = Math.floor((e.clientY - op.laneRect.top) / rowHeight);
        const curTrackIdx = Math.max(0, Math.min(visibleTracks.length - 1, op.startTrackIdx + relRow));
        op.currentSample = curSample;
        op.currentTrackIdx = curTrackIdx;
        setMarqueeBox({
          startTrackIdx: Math.min(op.startTrackIdx, curTrackIdx),
          endTrackIdx: Math.max(op.startTrackIdx, curTrackIdx),
          startPct: (Math.min(op.startSample, curSample) / totalSamples) * 100,
          endPct: (Math.max(op.startSample, curSample) / totalSamples) * 100,
        });
      }
    };

    const onPointerUp = () => {
      const op = dragOpRef.current;
      if (op && op.kind === 'block-marquee') {
        const i0 = Math.min(op.startTrackIdx, op.currentTrackIdx);
        const i1 = Math.max(op.startTrackIdx, op.currentTrackIdx);
        const targetTrackIds = visibleTracks.slice(i0, i1 + 1).map((t) => t.id);
        const count = store.selectBlockInRange(targetTrackIds, op.startSample, op.currentSample);
        setStatusBanner(
          count > 0
            ? `Bloco selecionado: ${count} clips em ${targetTrackIds.length} faixa(s).`
            : 'Nenhum clip no bloco selecionado.',
        );
        setMarqueeBox(null);
      }
      dragOpRef.current = null;
    };

    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    return () => {
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
    };
  }, [store, visibleTracks]);

  const handleApplyBeatGrid = async (override?: { tempo_multiplier?: number; bpm?: number }) => {
    if (!daw.projectId) return;
    setStatusBanner(null);
    try {
      const parsedBpm = Number(manualBpmInput);
      const parsedOffsetSec = Math.max(0, (Number(manualOffsetMs) || 0) / 1000);
      const updated = await updateBeatGrid(daw.projectId, {
        bpm: override?.bpm ?? (override?.tempo_multiplier ? undefined : Number.isFinite(parsedBpm) ? parsedBpm : undefined),
        tempo_multiplier: override?.tempo_multiplier,
        downbeat_offset_seconds: parsedOffsetSec,
      });
      store.setBeatGrid(updated.beat_grid);
      setManualBpmInput(updated.beat_grid.bpm.toFixed(1));
      setManualOffsetMs(String(Math.round(updated.beat_grid.downbeat_offset_seconds * 1000)));
      setStatusBanner(`Grade sincronizada: ${updated.beat_grid.bpm.toFixed(1)} BPM.`);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : 'Erro ao atualizar grade musical.');
    }
  };

  const handleSaveSession = async () => {
    if (!daw.projectId) return;
    setSaving(true);
    setStatusBanner(null);
    try {
      await saveDawSession(daw.projectId, {
        tracks: daw.present.tracks,
        master_mixer: daw.present.masterMixer,
        beat_grid: daw.present.beatGrid,
      });
      store.markSaved();
      setStatusBanner('Sessão DAW salva em disco com sucesso.');
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : 'Falha ao salvar sessão.');
    } finally {
      setSaving(false);
    }
  };

  const handleOpenExtractionForTrack = (trackId: string) => {
    setExtractInitialSourceId(trackId);
    setExtractFeedback(null);
    setExtractModalOpen(true);
  };

  const handleSubmitExtraction = async (payload: ExtractionModalSubmit) => {
    if (!daw.projectId) return;
    setExtractBusy(true);
    setExtractFeedback(null);
    try {
      const res = await extractLayerOnDemand(daw.projectId, {
        prompt: payload.prompt,
        label: payload.label,
        source_track_id: payload.sourceTrackId,
        start_seconds: payload.useLoopRegion ? daw.loopStartSeconds : undefined,
        end_seconds: payload.useLoopRegion ? daw.loopEndSeconds : undefined,
        discard_if_silent: payload.discardIfSilent,
        silence_threshold_dbfs: -48.0,
      });
      setExtractFeedback(`${res.message} A reprodução continua normalmente em segundo plano.`);
    } catch (err) {
      setExtractBusy(false);
      setExtractFeedback(err instanceof Error ? err.message : 'Falha ao extrair camada.');
    }
  };

  const handleUndoExtraction = async (extractionId?: string) => {
    if (!daw.projectId) return;
    setExtractBusy(true);
    try {
      const res = await undoExtraction(daw.projectId, extractionId);
      const { updatedTrackIds } = store.mergeBackendProject(res.project);
      if (engineRef.current) {
        for (const tid of updatedTrackIds) {
          await engineRef.current.reloadTrackBuffer(daw.projectId, tid);
        }
      }
      setExtractFeedback(res.message);
      setStatusBanner(res.message);
    } catch (err) {
      setExtractFeedback(err instanceof Error ? err.message : 'Não foi possível desfazer.');
    } finally {
      setExtractBusy(false);
    }
  };

  const handleSectionClick = (section: SongSection, setLoop: boolean) => {
    if (setLoop) {
      store.setLoop(true, section.start_seconds, section.end_seconds);
      handleSeek(section.start_seconds);
      setStatusBanner(`Loop definido em '${section.label}'.`);
    } else {
      handleSeek(section.start_seconds);
    }
  };

  const getPeaksForZoom = (track: Track): number[] => {
    const pyr = peaksByTrack[track.id];
    if (pyr) {
      if (daw.zoomLevel >= 4 && pyr.detail.length > 0) return pyr.detail;
      if (daw.zoomLevel >= 2 && pyr.medium.length > 0) return pyr.medium;
      if (pyr.overview.length > 0) return pyr.overview;
    }
    return track.waveform_peaks.length > 0 ? track.waveform_peaks : [0.2, 0.4, 0.3, 0.5];
  };

  if (loadingProject) {
    return (
      <section className="rack-panel" id="daw-loading-panel">
        <p className="empty-projects__title">Carregando estação de remixagem StemForge DAW...</p>
      </section>
    );
  }

  if (loadError) {
    return (
      <section className="rack-panel" id="daw-error-panel">
        <p className="project-error-note">{loadError}</p>
        <button type="button" className="btn-ghost-sm" onClick={onBack} style={{ marginTop: 12 }}>
          ← Voltar à Biblioteca
        </button>
      </section>
    );
  }

  const totalSamples = Math.max(1, daw.numSamples);
  const beatGrid = daw.present.beatGrid;
  const effectiveRemixBpm = (beatGrid.bpm * daw.globalSpeedRatio).toFixed(1);
  const loopLeftPct = daw.durationSeconds > 0 ? (daw.loopStartSeconds / daw.durationSeconds) * 100 : 0;
  const loopWidthPct =
    daw.durationSeconds > 0
      ? Math.max(1.5, ((daw.loopEndSeconds - daw.loopStartSeconds) / daw.durationSeconds) * 100)
      : 0;
  const timelineTrackWidthPct = Math.round(daw.zoomLevel * 100);

  return (
    <div className="daw-workspace" id="daw-workspace">
      {/* ==================== TOP TRANSPORT & REMIX CONTROL BAR ==================== */}
      <section className="rack-panel daw-transport-bar" aria-label="Barra de transporte da estação de remixagem">
        <div className="daw-transport-row">
          <div className="daw-transport-group">
            <button id="daw-back-btn" type="button" className="btn-ghost-sm" onClick={onBack}>
              ← Biblioteca
            </button>
            <div className="daw-project-meta">
              <h1 className="daw-project-title">{daw.projectName}</h1>
              <span className="mono-tag">
                {daw.present.tracks.length} faixas · Áudio {loadedAudioCount}/{totalAudioCount} ·{' '}
                {beatGrid.musical_key} {beatGrid.musical_scale}
                {beatGrid.harmonic_sources_used.length > 0 && !beatGrid.harmonic_sources_used.includes('drums')
                  ? ' (harmônico s/ bateria)'
                  : ''}
              </span>
            </div>
          </div>

          {/* Primary Transport Buttons & Dual Bar:Beat / Minutes Display */}
          <div className="daw-transport-group daw-transport-controls">
            <button
              id="daw-rewind-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={handleRewindStart}
              title="Voltar ao início (Home)"
            >
              ⏮
            </button>
            <button
              id="daw-play-btn"
              type="button"
              className={`btn-primary btn-primary--sm ${isPlaying ? 'daw-btn-active' : ''}`}
              onClick={handleTogglePlay}
              title="Reproduzir / Pausar (Espaço)"
            >
              {isPlaying ? '❚❚ Pausar' : '▶ Tocar'}
            </button>
            <button
              id="daw-stop-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={handleStop}
              title="Parar (Shift+Espaço)"
            >
              ■ Parar
            </button>

            <div className="dual-timecode-display" aria-label="Visor em compassos e minutos">
              <span className="dual-timecode__bars" ref={timecodeBarRef} id="daw-timecode-bars">
                {formatBarsBeats(
                  playheadSec,
                  beatGrid.bpm,
                  beatGrid.downbeat_offset_seconds,
                  beatGrid.time_signature_numerator,
                )}
              </span>
              <span className="dual-timecode__sep">|</span>
              <span className="dual-timecode__mins" ref={timecodeMinRef} id="daw-timecode">
                {formatTimecode(playheadSec)}
              </span>
            </div>

            <button
              id="daw-loop-btn"
              type="button"
              className={`btn-ghost-sm ${daw.loopEnabled ? 'daw-toggle-on' : ''}`}
              onClick={() => store.setLoop(!daw.loopEnabled)}
              title="Loop (L)"
            >
              ↻ Loop
            </button>
            <button
              id="daw-metronome-btn"
              type="button"
              className={`btn-ghost-sm ${daw.metronomeEnabled ? 'daw-toggle-on' : ''}`}
              onClick={() => store.setMetronome(!daw.metronomeEnabled)}
              title="Metrônomo (M)"
            >
              ♩ Metrônomo
            </button>
            <button
              id="daw-undo-btn"
              type="button"
              className="btn-ghost-sm"
              disabled={!store.canUndo()}
              onClick={() => store.undo()}
              title="Desfazer (Ctrl+Z)"
            >
              ↶
            </button>
            <button
              id="daw-redo-btn"
              type="button"
              className="btn-ghost-sm"
              disabled={!store.canRedo()}
              onClick={() => store.redo()}
              title="Refazer (Ctrl+Y)"
            >
              ↷
            </button>
            <button
              id="daw-save-btn"
              type="button"
              className="btn-ghost-sm"
              disabled={saving || !daw.dirty}
              onClick={() => void handleSaveSession()}
            >
              {saving ? 'Salvando...' : daw.dirty ? 'Salvar*' : 'Salvo'}
            </button>
          </div>
        </div>

        {/* Musical Brain, Rhythmic Grid (1/16..4 bars) & Global Remix Tempo Strip */}
        <div className="daw-brain-row">
          <div className="daw-brain-group">
            <label className="daw-mini-field" htmlFor="daw-bpm-input">
              <span>BPM</span>
              <input
                id="daw-bpm-input"
                type="number"
                step="0.1"
                min="30"
                max="320"
                className="studio-input daw-num-input"
                value={manualBpmInput}
                onChange={(e) => setManualBpmInput(e.target.value)}
              />
            </label>
            <button
              id="daw-halftime-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={() => void handleApplyBeatGrid({ tempo_multiplier: 0.5 })}
            >
              ÷2
            </button>
            <button
              id="daw-doubletime-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={() => void handleApplyBeatGrid({ tempo_multiplier: 2.0 })}
            >
              ×2
            </button>
            <label className="daw-mini-field" htmlFor="daw-offset-input">
              <span>C1 (ms)</span>
              <input
                id="daw-offset-input"
                type="number"
                step="5"
                min="0"
                className="studio-input daw-num-input"
                value={manualOffsetMs}
                onChange={(e) => setManualOffsetMs(e.target.value)}
              />
            </label>
            <button
              id="daw-apply-grid-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={() => void handleApplyBeatGrid()}
            >
              Aplicar
            </button>
            <span className="readout-chip" id="daw-key-badge">
              <span className="led led--amber" aria-hidden="true" />
              <span>
                {beatGrid.musical_key} {beatGrid.musical_scale}
              </span>
            </span>
          </div>

          <div className="daw-brain-group">
            {/* Rhythmic Grid Snap Selector (1/16 up to 4 bars) */}
            <label className="daw-mini-field" htmlFor="daw-grid-division">
              <span>Grade</span>
              <select
                id="daw-grid-division"
                className="studio-select daw-grid-select"
                value={daw.gridDivision}
                onChange={(e) => store.setGridDivision(e.target.value as GridDivision)}
              >
                {GRID_DIVISIONS.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.label}
                  </option>
                ))}
              </select>
            </label>

            {/* Global Remix Tempo Control (0.5x .. 2.0x) */}
            <label className="daw-mini-field daw-remix-tempo" htmlFor="daw-global-speed">
              <span>Remix {effectiveRemixBpm} BPM ({daw.globalSpeedRatio.toFixed(2)}x)</span>
              <input
                id="daw-global-speed"
                type="range"
                min="0.5"
                max="2.0"
                step="0.05"
                value={daw.globalSpeedRatio}
                onChange={(e) => store.setGlobalSpeedRatio(Number(e.target.value))}
              />
              {daw.globalSpeedRatio !== 1.0 && (
                <button
                  type="button"
                  className="btn-ghost-sm"
                  onClick={() => store.setGlobalSpeedRatio(1.0)}
                >
                  1.0x
                </button>
              )}
            </label>

            <button
              id="daw-open-extract-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={() => {
                setExtractInitialSourceId(null);
                setExtractFeedback(null);
                setExtractModalOpen(true);
              }}
            >
              + Extrair Camada
            </button>

            <button
              id="daw-open-export-btn"
              type="button"
              className="btn-primary btn-primary--sm"
              onClick={() => setExportModalOpen(true)}
            >
              ↓ Exportar
            </button>
          </div>
        </div>

        {statusBanner && (
          <div className="daw-status-toast" id="daw-status-toast">
            {statusBanner}
          </div>
        )}
      </section>

      {/* ==================== TIMELINE TOOLS, ZOOM & CLIP ACTIONS BAR ==================== */}
      <section className="rack-panel daw-tools-strip" aria-label="Ferramentas da timeline e zoom">
        <div className="daw-transport-group">
          <button
            id="tool-select-btn"
            type="button"
            className={`btn-ghost-sm ${activeTool === 'select' ? 'daw-toggle-on' : ''}`}
            onClick={() => setActiveTool('select')}
            title="Mover e ajustar bordas/fades (V)"
          >
            ↖ Mover [V]
          </button>
          <button
            id="tool-cut-btn"
            type="button"
            className={`btn-ghost-sm ${activeTool === 'cut' ? 'daw-toggle-on' : ''}`}
            onClick={() => setActiveTool('cut')}
            title="Cortar clip no beat exato (C)"
          >
            ✂ Cortar [C]
          </button>
          <button
            id="tool-block-btn"
            type="button"
            className={`btn-ghost-sm ${activeTool === 'block' ? 'daw-toggle-on' : ''}`}
            onClick={() => setActiveTool('block')}
            title="Selecionar bloco em múltiplas faixas (B)"
          >
            ▦ Bloco [B]
          </button>
          <span className="toolbar-divider" aria-hidden="true" />
          <button
            id="clip-split-btn"
            type="button"
            className="btn-ghost-sm"
            onClick={handleCutAtPlayhead}
            title="Cortar clip(s) selecionados no playhead"
          >
            ✂ Cortar no Playhead
          </button>
          <button
            id="clip-duplicate-btn"
            type="button"
            className="btn-ghost-sm"
            disabled={daw.selectedClips.length === 0}
            onClick={() => store.duplicateSelectedClips()}
            title="Duplicar seleção (Ctrl+D)"
          >
            ⧉ Duplicar
          </button>
          <button
            id="clip-mute-btn"
            type="button"
            className="btn-ghost-sm"
            disabled={daw.selectedClips.length === 0}
            onClick={() => store.toggleMuteSelectedClips()}
            title="Silenciar clip(s) (Shift+M)"
          >
            🔇 Silenciar
          </button>
          <button
            id="clip-reverse-btn"
            type="button"
            className="btn-ghost-sm"
            disabled={!selectedClip || transformBusy}
            onClick={handleQuickReverseSelected}
            title="Reverter áudio do clip (R)"
          >
            ⇄ Reverter
          </button>
          <button
            id="clip-delete-btn"
            type="button"
            className="btn-ghost-sm"
            disabled={daw.selectedClips.length === 0}
            onClick={() => store.deleteSelectedClips()}
            title="Apagar clip(s) (Del)"
          >
            ✕ Apagar
          </button>
          {daw.selectedClips.length > 1 && (
            <span className="solo-active-badge" id="multi-select-badge">
              {daw.selectedClips.length} CLIPS SELECIONADOS
            </span>
          )}
        </div>

        {/* Smooth Continuous Zoom Controls */}
        <div className="daw-zoom-group" role="group" aria-label="Zoom suave da timeline">
          <span className="mono-tag">ZOOM {daw.zoomLevel.toFixed(1)}x</span>
          <button
            id="daw-zoom-out"
            type="button"
            className="btn-ghost-sm"
            onClick={() => store.setZoomLevel(daw.zoomLevel - 0.5)}
          >
            −
          </button>
          <input
            id="daw-zoom-slider"
            type="range"
            min="1"
            max="8"
            step="0.25"
            className="zoom-range-input"
            value={daw.zoomLevel}
            onChange={(e) => store.setZoomLevel(Number(e.target.value))}
            aria-label="Controle contínuo de zoom"
          />
          <button
            id="daw-zoom-in"
            type="button"
            className="btn-ghost-sm"
            onClick={() => store.setZoomLevel(daw.zoomLevel + 0.5)}
          >
            +
          </button>
          <button
            id="daw-zoom-2x"
            type="button"
            className={`btn-ghost-sm ${daw.zoomLevel === 2 ? 'daw-toggle-on' : ''}`}
            onClick={() => store.setZoomLevel(2)}
          >
            2x
          </button>
        </div>
      </section>

      {/* ==================== CENTER MULTITRACK TIMELINE + LEFT FOLDER SIDEBAR ==================== */}
      <section className="rack-panel daw-timeline-panel" id="daw-timeline-panel" aria-label="Timeline multitrack com pastas expansíveis">
        <div className="daw-timeline-scroll">
          <div className="daw-timeline-canvas" style={{ minWidth: `${timelineTrackWidthPct}%` }}>
            {/* Section Markers Row */}
            {beatGrid.sections.length > 0 && (
              <div className="daw-timeline-row daw-timeline-row--sections">
                <div className="daw-track-header daw-track-header--ruler">
                  <span className="mono-tag">SEÇÕES</span>
                </div>
                <div className="daw-sections-lane" id="daw-sections-bar">
                  {beatGrid.sections.map((sec) => {
                    const leftPct = (sec.start_sample / totalSamples) * 100;
                    const widthPct = Math.max(4, ((sec.end_sample - sec.start_sample) / totalSamples) * 100);
                    return (
                      <div
                        key={sec.id}
                        className="timeline-section-block"
                        style={{ left: `${leftPct}%`, width: `${widthPct}%`, borderBottomColor: sec.color }}
                      >
                        <button
                          type="button"
                          className="timeline-section-block__btn"
                          onClick={() => handleSectionClick(sec, false)}
                        >
                          <strong>{sec.label}</strong>
                          <span>C{sec.start_bar}–{sec.end_bar}</span>
                        </button>
                        <button
                          type="button"
                          className="timeline-section-block__loop"
                          onClick={() => handleSectionClick(sec, true)}
                          title={`Loop em ${sec.label}`}
                        >
                          ↻
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Bar & Beat Ruler + Draggable Loop Bar */}
            <div className="daw-timeline-row daw-timeline-row--ruler">
              <div className="daw-track-header daw-track-header--ruler">
                <span className="mono-tag">PASTAS · {daw.present.tracks.length} FAIXAS</span>
                {anySoloActive && <span className="solo-active-badge">SOLO ATIVO</span>}
              </div>
              <div
                className="daw-ruler-lane"
                id="daw-beat-ruler"
                onClick={(e) => {
                  if ((e.target as HTMLElement).closest('.daw-loop-band')) return;
                  const rect = e.currentTarget.getBoundingClientRect();
                  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                  handleSeek(ratio * daw.durationSeconds);
                }}
              >
                {/* Draggable Loop Region Bar (left/center/right handles) */}
                <div
                  id="daw-draggable-loop-bar"
                  className={`daw-loop-band ${daw.loopEnabled ? 'daw-loop-band--enabled' : 'daw-loop-band--idle'}`}
                  style={{ left: `${loopLeftPct}%`, width: `${loopWidthPct}%` }}
                  title="Arraste para mover a região de loop; use as bordas para redimensionar"
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    const ruler = e.currentTarget.parentElement;
                    if (!ruler) return;
                    dragOpRef.current = {
                      kind: 'loop-move',
                      startClientX: e.clientX,
                      initialLoopStart: daw.loopStartSeconds,
                      initialLoopEnd: daw.loopEndSeconds,
                      rulerWidthPx: ruler.getBoundingClientRect().width,
                    };
                  }}
                >
                  <span
                    className="loop-handle loop-handle--left"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      const ruler = e.currentTarget.parentElement?.parentElement;
                      if (!ruler) return;
                      dragOpRef.current = {
                        kind: 'loop-left',
                        startClientX: e.clientX,
                        initialLoopStart: daw.loopStartSeconds,
                        initialLoopEnd: daw.loopEndSeconds,
                        rulerWidthPx: ruler.getBoundingClientRect().width,
                      };
                    }}
                  />
                  <span className="loop-label">LOOP</span>
                  <span
                    className="loop-handle loop-handle--right"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      const ruler = e.currentTarget.parentElement?.parentElement;
                      if (!ruler) return;
                      dragOpRef.current = {
                        kind: 'loop-right',
                        startClientX: e.clientX,
                        initialLoopStart: daw.loopStartSeconds,
                        initialLoopEnd: daw.loopEndSeconds,
                        rulerWidthPx: ruler.getBoundingClientRect().width,
                      };
                    }}
                  />
                </div>

                {beatGrid.beats.map((b) => {
                  const leftPct = (b.sample_position / totalSamples) * 100;
                  return (
                    <div
                      key={b.index}
                      className={`daw-beat-tick ${b.is_downbeat ? 'daw-beat-tick--bar' : ''}`}
                      style={{ left: `${leftPct}%` }}
                    >
                      {b.is_downbeat && <span>{b.bar_number}</span>}
                    </div>
                  );
                })}
                <div
                  ref={playheadRef}
                  className="daw-playhead-marker"
                  style={{
                    left: `${daw.durationSeconds > 0 ? (playheadSec / daw.durationSeconds) * 100 : 0}%`,
                  }}
                />
              </div>
            </div>

            {/* Color-Coded Expandable Folders & Synchronized Track Lanes */}
            {folderGroups.map((folder) => {
              const isCollapsed = collapsedFolders[folder.id];
              const folderTrackIds = folder.tracks.map((t) => t.id);
              const folderAllMuted = folder.tracks.every((t) => t.mixer.mute);
              const folderAllSolo = folder.tracks.every((t) => t.mixer.solo);

              return (
                <div key={folder.id} className="daw-folder-section" id={`folder-group-${folder.id}`}>
                  {/* Folder Header Row */}
                  <div className="daw-timeline-row daw-timeline-row--folder">
                    <div
                      className="daw-track-header daw-folder-header"
                      style={{ borderLeft: `3px solid ${folder.color}` }}
                    >
                      <button
                        type="button"
                        id={`folder-toggle-${folder.id}`}
                        className="folder-toggle-btn"
                        aria-expanded={!isCollapsed}
                        onClick={() =>
                          setCollapsedFolders((prev) => ({ ...prev, [folder.id]: !prev[folder.id] }))
                        }
                      >
                        <span>{isCollapsed ? '▶' : '▼'}</span>
                        <strong>{folder.label}</strong>
                        <span className="mono-tag">({folder.tracks.length})</span>
                      </button>
                      <div className="daw-ms-btns">
                        <button
                          type="button"
                          className={`ms-btn ${folderAllMuted ? 'ms-btn--mute' : ''}`}
                          title={`Mute pasta ${folder.label}`}
                          onClick={() => store.toggleFolderMute(folderTrackIds)}
                        >
                          M
                        </button>
                        <button
                          type="button"
                          className={`ms-btn ${folderAllSolo ? 'ms-btn--solo' : ''}`}
                          title={`Solo pasta ${folder.label}`}
                          onClick={() => store.toggleFolderSolo(folderTrackIds)}
                        >
                          S
                        </button>
                      </div>
                    </div>
                    <div className="daw-folder-lane-bar" />
                  </div>

                  {/* Tracks inside expanded folder */}
                  {!isCollapsed &&
                    folder.tracks.map((track) => {
                      const audible = audibilityMap.get(track.id) ?? true;
                      const visibleRowIndex = visibleTracks.findIndex((t) => t.id === track.id);
                      const peaks = getPeaksForZoom(track);
                      const maxBars = Math.min(
                        peaks.length,
                        daw.zoomLevel >= 4 ? 220 : daw.zoomLevel >= 2 ? 130 : 80,
                      );
                      const stride = Math.max(1, Math.floor(peaks.length / Math.max(1, maxBars)));
                      const sampledPeaks: number[] = [];
                      for (let i = 0; i < peaks.length; i += stride) {
                        sampledPeaks.push(peaks[i]);
                      }

                      const marqueeCoversRow =
                        marqueeBox !== null &&
                        visibleRowIndex >= marqueeBox.startTrackIdx &&
                        visibleRowIndex <= marqueeBox.endTrackIdx;

                      return (
                        <div
                          key={track.id}
                          className={`daw-timeline-row ${!audible ? 'daw-timeline-row--silenced' : ''}`}
                          id={`daw-track-row-${track.id}`}
                        >
                          {/* Left Track Header: Editable Name, M/S, Quick Volume, +Extrair */}
                          <div className="daw-track-header daw-track-header--rich">
                            <span
                              className="layer-color-bar"
                              style={{ backgroundColor: folder.color }}
                              aria-hidden="true"
                            />
                            <div className="daw-track-header__body">
                              <div className="daw-track-title-line">
                                {editingTrackId === track.id ? (
                                  <input
                                    type="text"
                                    className="track-rename-input"
                                    value={editingTrackName}
                                    autoFocus
                                    onChange={(e) => setEditingTrackName(e.target.value)}
                                    onBlur={() => {
                                      store.renameTrack(track.id, editingTrackName);
                                      setEditingTrackId(null);
                                    }}
                                    onKeyDown={(e) => {
                                      if (e.key === 'Enter') {
                                        store.renameTrack(track.id, editingTrackName);
                                        setEditingTrackId(null);
                                      } else if (e.key === 'Escape') {
                                        setEditingTrackId(null);
                                      }
                                    }}
                                  />
                                ) : (
                                  <span
                                    className="daw-track-name"
                                    title="Clique duplo para renomear faixa"
                                    onDoubleClick={() => {
                                      setEditingTrackId(track.id);
                                      setEditingTrackName(track.name);
                                    }}
                                  >
                                    {track.name}
                                  </span>
                                )}
                                <button
                                  type="button"
                                  id={`extract-from-${track.id}`}
                                  className="track-extract-btn"
                                  title={`Extrair nova camada de ${track.name}`}
                                  onClick={() => handleOpenExtractionForTrack(track.id)}
                                >
                                  + Extrair
                                </button>
                              </div>

                              <div className="daw-track-quick-row">
                                <input
                                  type="range"
                                  className="track-quick-vol"
                                  min="0"
                                  max="1"
                                  step="0.01"
                                  value={dbToFaderPosition(track.mixer.volume_db)}
                                  onChange={(e) =>
                                    store.setTrackMixer(
                                      track.id,
                                      { volume_db: faderPositionToDb(Number(e.target.value)) },
                                      false,
                                    )
                                  }
                                  aria-label={`Volume rápido ${track.name}`}
                                />
                                <div className="daw-track-meter-h">
                                  <div
                                    className="daw-track-meter-h__fill"
                                    ref={(el) => {
                                      trackMeterFillRefs.current[track.id] = el;
                                    }}
                                  />
                                </div>
                              </div>
                            </div>

                            <div className="daw-ms-btns">
                              <button
                                type="button"
                                id={`tl-mute-${track.id}`}
                                className={`ms-btn ${track.mixer.mute ? 'ms-btn--mute' : ''}`}
                                onClick={() => store.toggleTrackMute(track.id)}
                                title="Mute"
                              >
                                M
                              </button>
                              <button
                                type="button"
                                id={`tl-solo-${track.id}`}
                                className={`ms-btn ${track.mixer.solo ? 'ms-btn--solo' : ''}`}
                                onClick={() => store.toggleTrackSolo(track.id)}
                                title="Solo"
                              >
                                S
                              </button>
                            </div>
                          </div>

                          {/* Center Track Lane: Clips with Trim Borders, Visual Fades & Multi-Track Marquee */}
                          <div
                            className={`daw-track-lane ${activeTool === 'cut' ? 'daw-track-lane--cut' : ''}`}
                            onPointerDown={(e) => {
                              if (activeTool === 'block') {
                                e.stopPropagation();
                                const rect = e.currentTarget.getBoundingClientRect();
                                const ratioX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                                const sSample = Math.round(ratioX * totalSamples);
                                dragOpRef.current = {
                                  kind: 'block-marquee',
                                  startTrackIdx: Math.max(0, visibleRowIndex),
                                  currentTrackIdx: Math.max(0, visibleRowIndex),
                                  startSample: sSample,
                                  currentSample: sSample,
                                  laneRect: rect,
                                };
                              }
                            }}
                            onClick={(e) => {
                              if (activeTool === 'block') return;
                              if ((e.target as HTMLElement).closest('.daw-clip-block')) return;
                              const rect = e.currentTarget.getBoundingClientRect();
                              const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                              handleSeek(ratio * daw.durationSeconds);
                            }}
                          >
                            {beatGrid.beats
                              .filter((b) => b.is_downbeat)
                              .map((b) => (
                                <span
                                  key={b.index}
                                  className="daw-grid-line"
                                  style={{ left: `${(b.sample_position / totalSamples) * 100}%` }}
                                />
                              ))}

                            {marqueeCoversRow && marqueeBox && (
                              <div
                                className="daw-marquee-overlay"
                                style={{
                                  left: `${marqueeBox.startPct}%`,
                                  width: `${Math.max(0.5, marqueeBox.endPct - marqueeBox.startPct)}%`,
                                }}
                              />
                            )}

                            {track.clips.map((clip) => {
                              const rate = clip.processed_cache_key
                                ? 1
                                : clip.time_stretch_ratio > 0
                                  ? clip.time_stretch_ratio
                                  : 1;
                              const leftPct = (clip.start_sample / totalSamples) * 100;
                              const widthPct = Math.max(
                                1.5,
                                ((clip.duration_samples / rate) / totalSamples) * 100,
                              );
                              const isSelected = selectedClipKeySet.has(`${track.id}:${clip.id}`);
                              const fadeInPct = Math.min(
                                45,
                                (clip.fade_in_samples / Math.max(1, clip.duration_samples)) * 100,
                              );
                              const fadeOutPct = Math.min(
                                45,
                                (clip.fade_out_samples / Math.max(1, clip.duration_samples)) * 100,
                              );

                              return (
                                <div
                                  key={clip.id}
                                  id={`daw-clip-${clip.id}`}
                                  className={`daw-clip-block ${isSelected ? 'daw-clip-block--selected' : ''} ${clip.muted ? 'daw-clip-block--muted' : ''}`}
                                  style={{
                                    left: `${leftPct}%`,
                                    width: `${Math.min(100 - leftPct, widthPct)}%`,
                                    borderTopColor: folder.color,
                                  }}
                                  onPointerDown={(e) => {
                                    e.stopPropagation();
                                    const lane = e.currentTarget.parentElement;
                                    if (!lane) return;
                                    const laneRect = lane.getBoundingClientRect();

                                    if (activeTool === 'cut') {
                                      const ratioX = Math.max(
                                        0,
                                        Math.min(1, (e.clientX - laneRect.left) / laneRect.width),
                                      );
                                      const clickSample = Math.round(ratioX * totalSamples);
                                      store.splitClip(track.id, clip.id, clickSample);
                                      return;
                                    }

                                    if (activeTool === 'block') {
                                      store.selectClip(track.id, clip.id, true);
                                      return;
                                    }

                                    if (e.shiftKey) {
                                      store.selectClip(track.id, clip.id, true);
                                      return;
                                    }

                                    const alreadyInMulti =
                                      daw.selectedClips.length > 1 && isSelected;
                                    if (!alreadyInMulti) {
                                      store.selectClip(track.id, clip.id, false);
                                    }

                                    dragOpRef.current = {
                                      kind: 'move-clip',
                                      trackId: track.id,
                                      clipId: clip.id,
                                      startClientX: e.clientX,
                                      initialStartSample: clip.start_sample,
                                      laneWidthPx: laneRect.width,
                                      multiMove: alreadyInMulti,
                                    };
                                  }}
                                >
                                  {/* Visual Trim Handles (Left & Right Borders) */}
                                  <span
                                    className="clip-trim-handle clip-trim-handle--left"
                                    title="Arraste para ajustar borda esquerda"
                                    onPointerDown={(e) => {
                                      e.stopPropagation();
                                      const lane = e.currentTarget.parentElement?.parentElement;
                                      if (!lane) return;
                                      store.selectClip(track.id, clip.id, false);
                                      dragOpRef.current = {
                                        kind: 'trim-left',
                                        trackId: track.id,
                                        clipId: clip.id,
                                        startClientX: e.clientX,
                                        initialStartSample: clip.start_sample,
                                        initialOffsetSample: clip.offset_samples,
                                        initialDurationSample: clip.duration_samples,
                                        laneWidthPx: lane.getBoundingClientRect().width,
                                      };
                                    }}
                                  />
                                  <span
                                    className="clip-trim-handle clip-trim-handle--right"
                                    title="Arraste para ajustar borda direita"
                                    onPointerDown={(e) => {
                                      e.stopPropagation();
                                      const lane = e.currentTarget.parentElement?.parentElement;
                                      if (!lane) return;
                                      store.selectClip(track.id, clip.id, false);
                                      dragOpRef.current = {
                                        kind: 'trim-right',
                                        trackId: track.id,
                                        clipId: clip.id,
                                        startClientX: e.clientX,
                                        initialStartSample: clip.start_sample,
                                        initialOffsetSample: clip.offset_samples,
                                        initialDurationSample: clip.duration_samples,
                                        laneWidthPx: lane.getBoundingClientRect().width,
                                      };
                                    }}
                                  />

                                  {/* Visual Fade In & Fade Out Handles + Shaded Overlays */}
                                  {fadeInPct > 1 && (
                                    <span
                                      className="clip-fade-shade clip-fade-shade--in"
                                      style={{ width: `${fadeInPct}%` }}
                                    />
                                  )}
                                  {fadeOutPct > 1 && (
                                    <span
                                      className="clip-fade-shade clip-fade-shade--out"
                                      style={{ width: `${fadeOutPct}%` }}
                                    />
                                  )}
                                  <span
                                    className="clip-fade-handle clip-fade-handle--in"
                                    style={{ left: `${fadeInPct}%` }}
                                    title="Arraste para ajustar Fade In"
                                    onPointerDown={(e) => {
                                      e.stopPropagation();
                                      const lane = e.currentTarget.parentElement?.parentElement;
                                      if (!lane) return;
                                      dragOpRef.current = {
                                        kind: 'fade-in',
                                        trackId: track.id,
                                        clipId: clip.id,
                                        startClientX: e.clientX,
                                        initialFadeSamples: clip.fade_in_samples,
                                        clipDurationSamples: clip.duration_samples,
                                        laneWidthPx: lane.getBoundingClientRect().width,
                                      };
                                    }}
                                  />
                                  <span
                                    className="clip-fade-handle clip-fade-handle--out"
                                    style={{ right: `${fadeOutPct}%` }}
                                    title="Arraste para ajustar Fade Out"
                                    onPointerDown={(e) => {
                                      e.stopPropagation();
                                      const lane = e.currentTarget.parentElement?.parentElement;
                                      if (!lane) return;
                                      dragOpRef.current = {
                                        kind: 'fade-out',
                                        trackId: track.id,
                                        clipId: clip.id,
                                        startClientX: e.clientX,
                                        initialFadeSamples: clip.fade_out_samples,
                                        clipDurationSamples: clip.duration_samples,
                                        laneWidthPx: lane.getBoundingClientRect().width,
                                      };
                                    }}
                                  />

                                  <div className="daw-clip-header">
                                    <span className="daw-clip-label">{clip.name}</span>
                                    <span className="daw-clip-badges">
                                      {clip.pitch_semitones !== 0 && (
                                        <span className="clip-mini-badge">
                                          {clip.pitch_semitones > 0 ? `+${clip.pitch_semitones}` : clip.pitch_semitones}st
                                        </span>
                                      )}
                                      {clip.time_stretch_ratio !== 1 && (
                                        <span className="clip-mini-badge">{clip.time_stretch_ratio.toFixed(2)}x</span>
                                      )}
                                      {clip.reversed && <span className="clip-mini-badge">⇄ REV</span>}
                                    </span>
                                  </div>

                                  <div className="daw-clip-wave" aria-hidden="true">
                                    {sampledPeaks.map((p, idx) => (
                                      <span
                                        key={idx}
                                        style={{
                                          height: `${Math.max(12, Math.round(p * 100))}%`,
                                          backgroundColor: folder.color,
                                        }}
                                      />
                                    ))}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      );
                    })}
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* ==================== BOTTOM SWITCHABLE DOCK: MIXER CONSOLE <-> CLIP INSPECTOR ==================== */}
      <section className="rack-panel daw-bottom-dock" id="daw-bottom-dock" aria-label="Painel inferior de mixer e inspetor de clip">
        <div className="dock-tabs-bar">
          <div className="dock-tabs" role="tablist">
            <button
              id="dock-tab-mixer"
              type="button"
              role="tab"
              aria-selected={bottomTab === 'mixer'}
              className={`dock-tab-btn ${bottomTab === 'mixer' ? 'dock-tab-btn--active' : ''}`}
              onClick={() => setBottomTab('mixer')}
            >
              Console de Mixer ({daw.present.tracks.length} + Master)
            </button>
            <button
              id="dock-tab-inspector"
              type="button"
              role="tab"
              aria-selected={bottomTab === 'inspector'}
              className={`dock-tab-btn ${bottomTab === 'inspector' ? 'dock-tab-btn--active' : ''}`}
              onClick={() => setBottomTab('inspector')}
            >
              Inspetor do Clip {selectedClip ? `· ${selectedClip.name}` : ''}
            </button>
          </div>
          <span className="mono-tag">
            {bottomTab === 'mixer' ? '60 FPS METERING · SOFT LIMITER' : 'OFFLINE CACHE · RUBBERBAND 24-BIT'}
          </span>
        </div>

        {bottomTab === 'mixer' ? (
          <div className="mixer-rack-scroll" id="daw-mixer-panel">
            {daw.present.tracks.map((track) => {
              const audible = audibilityMap.get(track.id) ?? true;
              const faderPos = dbToFaderPosition(track.mixer.volume_db);
              return (
                <div
                  key={track.id}
                  id={`mixer-strip-${track.id}`}
                  className={`mixer-strip ${!audible ? 'mixer-strip--silenced' : ''}`}
                >
                  <div className="mixer-strip__header" style={{ borderTopColor: track.color }}>
                    <span className="mixer-strip__name" title={track.name}>
                      {track.name}
                    </span>
                  </div>

                  <div className="mixer-eq-block">
                    {(
                      [
                        { key: 'eq_high_db', label: 'HI' },
                        { key: 'eq_mid_db', label: 'MID' },
                        { key: 'eq_low_db', label: 'LOW' },
                      ] as const
                    ).map((band) => (
                      <label key={band.key} className="mixer-knob-row">
                        <span>{band.label}</span>
                        <input
                          type="range"
                          min="-18"
                          max="18"
                          step="0.5"
                          value={track.mixer[band.key]}
                          onChange={(e) =>
                            store.setTrackMixer(
                              track.id,
                              { [band.key]: Number(e.target.value) },
                              false,
                            )
                          }
                          aria-label={`${band.label} EQ ${track.name}`}
                        />
                        <span className="mono-val">
                          {track.mixer[band.key] > 0 ? `+${track.mixer[band.key]}` : track.mixer[band.key]}
                        </span>
                      </label>
                    ))}
                  </div>

                  <div className="mixer-dj-filter">
                    <div className="mixer-dj-filter__head">
                      <span>DJ FILTER</span>
                      <span className="mono-val">{formatDjFilterLabel(track.mixer.dj_filter ?? 0)}</span>
                    </div>
                    <input
                      id={`dj-filter-${track.id}`}
                      type="range"
                      min="-1"
                      max="1"
                      step="0.02"
                      value={track.mixer.dj_filter ?? 0}
                      onChange={(e) =>
                        store.setTrackMixer(track.id, { dj_filter: Number(e.target.value) }, false)
                      }
                      aria-label={`Filtro DJ ${track.name}`}
                    />
                  </div>

                  <label className="mixer-pan-row">
                    <span>PAN</span>
                    <input
                      type="range"
                      min="-1"
                      max="1"
                      step="0.05"
                      value={track.mixer.pan}
                      onChange={(e) =>
                        store.setTrackMixer(track.id, { pan: Number(e.target.value) }, false)
                      }
                      aria-label={`Panorama ${track.name}`}
                    />
                    <span className="mono-val">
                      {Math.abs(track.mixer.pan) < 0.04
                        ? 'C'
                        : track.mixer.pan < 0
                          ? `L${Math.round(Math.abs(track.mixer.pan) * 100)}`
                          : `R${Math.round(track.mixer.pan * 100)}`}
                    </span>
                  </label>

                  <div className="mixer-ms-row">
                    <button
                      type="button"
                      id={`mix-mute-${track.id}`}
                      className={`ms-btn ms-btn--wide ${track.mixer.mute ? 'ms-btn--mute' : ''}`}
                      onClick={() => store.toggleTrackMute(track.id)}
                    >
                      M
                    </button>
                    <button
                      type="button"
                      id={`mix-solo-${track.id}`}
                      className={`ms-btn ms-btn--wide ${track.mixer.solo ? 'ms-btn--solo' : ''}`}
                      onClick={() => store.toggleTrackSolo(track.id)}
                    >
                      S
                    </button>
                  </div>

                  <div className="mixer-fader-area">
                    <div className="mixer-v-meter">
                      <div
                        className="mixer-v-meter__fill"
                        ref={(el) => {
                          mixerMeterFillRefs.current[track.id] = el;
                        }}
                      />
                    </div>
                    <input
                      type="range"
                      className="mixer-v-fader"
                      min="0"
                      max="1"
                      step="0.005"
                      value={faderPos}
                      onChange={(e) =>
                        store.setTrackMixer(
                          track.id,
                          { volume_db: faderPositionToDb(Number(e.target.value)) },
                          false,
                        )
                      }
                      aria-label={`Volume dB ${track.name}`}
                    />
                  </div>
                  <span className="mixer-db-readout">
                    {track.mixer.volume_db <= -60 ? '-∞ dB' : `${track.mixer.volume_db.toFixed(1)} dB`}
                  </span>
                </div>
              );
            })}

            <div className="mixer-strip mixer-strip--master" id="mixer-strip-master">
              <div className="mixer-strip__header" style={{ borderTopColor: 'var(--accent-amber)' }}>
                <span className="mixer-strip__name">MASTER</span>
              </div>
              <div className="master-limiter-badge">
                <span className="led led--green" ref={masterClipLedRef} />
                <span>SOFT LIMITER</span>
              </div>
              <div className="mixer-ms-row">
                <button
                  type="button"
                  id="mix-mute-master"
                  className={`ms-btn ms-btn--wide ${daw.present.masterMixer.mute ? 'ms-btn--mute' : ''}`}
                  onClick={() => store.setMasterMixer({ mute: !daw.present.masterMixer.mute })}
                >
                  MUTE
                </button>
              </div>
              <div className="mixer-fader-area">
                <div className="mixer-v-meter mixer-v-meter--master">
                  <div className="mixer-v-meter__fill" ref={masterMeterFillRef} />
                </div>
                <input
                  type="range"
                  className="mixer-v-fader"
                  min="0"
                  max="1"
                  step="0.005"
                  value={dbToFaderPosition(daw.present.masterMixer.volume_db)}
                  onChange={(e) =>
                    store.setMasterMixer(
                      { volume_db: faderPositionToDb(Number(e.target.value)) },
                      false,
                    )
                  }
                  aria-label="Volume Master"
                />
              </div>
              <span className="mixer-db-readout">
                {daw.present.masterMixer.volume_db <= -60
                  ? '-∞ dB'
                  : `${daw.present.masterMixer.volume_db.toFixed(1)} dB`}
              </span>
            </div>
          </div>
        ) : (
          /* ==================== SELECTED CLIP INSPECTOR + OFFLINE TRANSFORM ==================== */
          <div className="clip-inspector-panel" id="daw-clip-inspector">
            {!selectedTrack || !selectedClip ? (
              <p className="progress-message">
                Clique em qualquer clip na timeline para inspecionar ganho, fades, afinação (-12 a +12 st),
                velocidade (0.5x a 2.0x) e reversão em qualidade de estúdio.
              </p>
            ) : (
              <div className="inspector-grid">
                <div className="inspector-card">
                  <div className="inspector-card__head">
                    <strong>{selectedClip.name}</strong>
                    <span className="mono-tag">Faixa: {selectedTrack.name}</span>
                  </div>
                  <div className="inspector-kv">
                    <span>Início: {formatTimecode(selectedClip.start_sample / daw.sampleRate)}</span>
                    <span>Duração: {(selectedClip.duration_samples / daw.sampleRate).toFixed(2)}s</span>
                    <span>Offset: {(selectedClip.offset_samples / daw.sampleRate).toFixed(2)}s</span>
                  </div>

                  <label className="inspector-slider">
                    <span>Ganho do Clip ({selectedClip.gain_db.toFixed(1)} dB)</span>
                    <input
                      type="range"
                      min="-24"
                      max="12"
                      step="0.5"
                      value={selectedClip.gain_db}
                      onChange={(e) =>
                        store.updateClipProps(selectedTrack.id, selectedClip.id, {
                          gain_db: Number(e.target.value),
                        })
                      }
                    />
                  </label>

                  <div className="inspector-two-col">
                    <label className="inspector-slider">
                      <span>Fade In ({Math.round((selectedClip.fade_in_samples / daw.sampleRate) * 1000)} ms)</span>
                      <input
                        type="range"
                        min="0"
                        max={Math.floor(selectedClip.duration_samples * 0.4)}
                        step="220"
                        value={selectedClip.fade_in_samples}
                        onChange={(e) =>
                          store.updateClipProps(selectedTrack.id, selectedClip.id, {
                            fade_in_samples: Number(e.target.value),
                          })
                        }
                      />
                    </label>
                    <label className="inspector-slider">
                      <span>Fade Out ({Math.round((selectedClip.fade_out_samples / daw.sampleRate) * 1000)} ms)</span>
                      <input
                        type="range"
                        min="0"
                        max={Math.floor(selectedClip.duration_samples * 0.4)}
                        step="220"
                        value={selectedClip.fade_out_samples}
                        onChange={(e) =>
                          store.updateClipProps(selectedTrack.id, selectedClip.id, {
                            fade_out_samples: Number(e.target.value),
                          })
                        }
                      />
                    </label>
                  </div>
                </div>

                <div className="inspector-card">
                  <div className="inspector-card__head">
                    <strong>Afinação, Velocidade &amp; Reversão (Cache de Estúdio)</strong>
                    <span className="mono-tag">44.1 kHz / 24-bit</span>
                  </div>

                  <label className="inspector-slider" htmlFor="inspector-pitch-slider">
                    <span>
                      Afinação: {clipPitchDraft > 0 ? `+${clipPitchDraft}` : clipPitchDraft} semitons (-12 a +12)
                    </span>
                    <input
                      id="inspector-pitch-slider"
                      type="range"
                      min="-12"
                      max="12"
                      step="1"
                      value={clipPitchDraft}
                      onChange={(e) => setClipPitchDraft(Number(e.target.value))}
                    />
                  </label>
                  <div className="quick-chip-row">
                    {[-12, -5, -2, 0, 2, 5, 12].map((st) => (
                      <button
                        key={st}
                        type="button"
                        className={`btn-ghost-sm ${clipPitchDraft === st ? 'daw-toggle-on' : ''}`}
                        onClick={() => setClipPitchDraft(st)}
                      >
                        {st > 0 ? `+${st}` : st}
                      </button>
                    ))}
                  </div>

                  <label className="inspector-slider" htmlFor="inspector-speed-slider">
                    <span>Velocidade: {clipSpeedDraft.toFixed(2)}x (0.50x a 2.00x sem artefatos)</span>
                    <input
                      id="inspector-speed-slider"
                      type="range"
                      min="0.5"
                      max="2.0"
                      step="0.05"
                      value={clipSpeedDraft}
                      onChange={(e) => setClipSpeedDraft(Number(e.target.value))}
                    />
                  </label>

                  <div className="inspector-actions-row">
                    <button
                      id="inspector-reverse-toggle"
                      type="button"
                      className={`btn-ghost-sm ${clipRevDraft ? 'daw-toggle-on' : ''}`}
                      onClick={() => setClipRevDraft((v) => !v)}
                    >
                      ⇄ Reverter Áudio {clipRevDraft ? '(Ativo)' : ''}
                    </button>
                    <button
                      id="inspector-apply-transform-btn"
                      type="button"
                      className="btn-primary btn-primary--sm"
                      disabled={transformBusy}
                      onClick={() =>
                        void handleTransformClip(selectedTrack, selectedClip, {
                          pitch: clipPitchDraft,
                          speed: clipSpeedDraft,
                          reversed: clipRevDraft,
                        })
                      }
                    >
                      {transformBusy ? 'Processando...' : 'Aplicar no Clip (Cache)'}
                    </button>
                    <button
                      id="inspector-apply-remix-btn"
                      type="button"
                      className="btn-ghost-sm"
                      disabled={transformBusy}
                      onClick={() => void handleTransformWholeRemix()}
                    >
                      Renderizar Remix Inteiro
                    </button>
                  </div>

                  {transformStatus && (
                    <p className="extract-feedback" id="inspector-transform-status">
                      {transformStatus}
                    </p>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* ==================== INTERACTIVE EXTRACTION MODAL ==================== */}
      <ExtractionModal
        open={extractModalOpen}
        tracks={daw.present.tracks}
        initialSourceTrackId={extractInitialSourceId}
        loopStartSeconds={daw.loopStartSeconds}
        loopEndSeconds={daw.loopEndSeconds}
        extractionHistory={daw.extractionHistory}
        busy={extractBusy}
        feedback={extractFeedback}
        onClose={() => setExtractModalOpen(false)}
        onSubmit={(payload) => void handleSubmitExtraction(payload)}
        onUndo={(extId) => void handleUndoExtraction(extId)}
      />

      {/* ==================== STUDIO EXPORT MODAL ==================== */}
      {daw.projectId && (
        <ExportModal
          open={exportModalOpen}
          projectId={daw.projectId}
          projectName={daw.projectName}
          tracks={daw.present.tracks}
          masterMixer={daw.present.masterMixer}
          beatGrid={daw.present.beatGrid}
          loopStartSeconds={daw.loopStartSeconds}
          loopEndSeconds={daw.loopEndSeconds}
          globalSpeedRatio={daw.globalSpeedRatio}
          latestJobEvent={latestJobEvent}
          onClose={() => setExportModalOpen(false)}
        />
      )}
    </div>
  );
}
