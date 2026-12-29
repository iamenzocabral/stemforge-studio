import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { MultitrackEngine, type EngineFrameTelemetry } from '../audio/MultitrackEngine';
import {
  computeDjFilterParams,
  dbToFaderPosition,
  faderPositionToDb,
} from '../audio/audioMath';
import {
  fetchProject,
  fetchTrackPeaks,
  saveDawSession,
  updateBeatGrid,
} from '../services/api';
import { DawStore, useDawStore } from '../store/dawStore';
import type { Project, SongSection, Track, WaveformPeaksPyramid } from '../types/studio';

interface DawWorkspaceProps {
  projectId: string;
  onBack: () => void;
}

type DawViewMode = 'split' | 'timeline' | 'mixer';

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

export function DawWorkspace({ projectId, onBack }: DawWorkspaceProps) {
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
  const [viewMode, setViewMode] = useState<DawViewMode>('split');
  const [peaksByTrack, setPeaksByTrack] = useState<Record<string, WaveformPeaksPyramid>>({});
  const [manualBpmInput, setManualBpmInput] = useState('120');
  const [manualOffsetMs, setManualOffsetMs] = useState('0');
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  // Direct 60 fps DOM refs for meters and playhead so 60 fps updates never trigger heavy React re-renders
  const trackMeterFillRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const mixerMeterFillRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const masterMeterFillRef = useRef<HTMLDivElement | null>(null);
  const masterClipLedRef = useRef<HTMLSpanElement | null>(null);
  const playheadRef = useRef<HTMLDivElement | null>(null);
  const timecodeRef = useRef<HTMLSpanElement | null>(null);
  const lastUiSyncRef = useRef(0);

  // Dragging clip state
  const dragStateRef = useRef<{
    trackId: string;
    clipId: string;
    startClientX: number;
    initialStartSample: number;
    laneWidthPx: number;
  } | null>(null);

  const applyTelemetryToDom = useCallback(
    (tel: EngineFrameTelemetry) => {
      const dur = store.getState().durationSeconds || 1;
      const pct = Math.max(0, Math.min(100, (tel.playheadSeconds / dur) * 100));
      if (playheadRef.current) {
        playheadRef.current.style.left = `${pct}%`;
      }
      if (timecodeRef.current) {
        timecodeRef.current.textContent = formatTimecode(tel.playheadSeconds);
      }

      for (const [trkId, reading] of Object.entries(tel.trackMeters)) {
        const levelPct = Math.round(Math.min(100, reading.rms * 100));
        const hFill = trackMeterFillRefs.current[trkId];
        if (hFill) {
          hFill.style.width = `${levelPct}%`;
        }
        const vFill = mixerMeterFillRefs.current[trkId];
        if (vFill) {
          vFill.style.height = `${levelPct}%`;
        }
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

  // Initialize project, Web Audio multitrack engine, and multi-resolution peaks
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

        // Fetch lightweight multi-resolution peak pyramids in parallel for fluid zoom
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

        // Preload multitrack audio buffers into Web Audio engine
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

  // Sync DAW store changes into the live Web Audio graph immediately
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
  }, [
    daw.present.tracks,
    daw.present.beatGrid,
    daw.present.masterMixer,
    daw.durationSeconds,
    daw.loopEnabled,
    daw.loopStartSeconds,
    daw.loopEndSeconds,
    daw.metronomeEnabled,
  ]);

  // Keyboard shortcuts: Space (play/pause), Ctrl+Z (undo), Ctrl+Shift+Z / Ctrl+Y (redo)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        const engine = engineRef.current;
        if (!engine) return;
        if (isPlaying) {
          engine.pause();
        } else {
          void engine.play();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          store.redo();
        } else {
          store.undo();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        store.redo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isPlaying, store]);

  const audibilityMap = useMemo(() => store.getTrackAudibility(), [daw.present.tracks, store]);
  const anySoloActive = useMemo(
    () => daw.present.tracks.some((t) => t.mixer.solo),
    [daw.present.tracks],
  );

  const selectedTrack = useMemo(
    () => daw.present.tracks.find((t) => t.id === daw.selectedTrackId) ?? null,
    [daw.present.tracks, daw.selectedTrackId],
  );
  const selectedClip = useMemo(
    () => selectedTrack?.clips.find((c) => c.id === daw.selectedClipId) ?? null,
    [selectedTrack, daw.selectedClipId],
  );

  const handleTogglePlay = () => {
    const engine = engineRef.current;
    if (!engine) return;
    if (isPlaying) {
      engine.pause();
    } else {
      void engine.play();
    }
  };

  const handleStop = () => {
    engineRef.current?.stop();
  };

  const handleSeek = (seconds: number) => {
    const clamped = Math.max(0, Math.min(daw.durationSeconds, seconds));
    setPlayheadSec(clamped);
    engineRef.current?.seek(clamped);
  };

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
      setStatusBanner(
        `Grade sincronizada: ${updated.beat_grid.bpm.toFixed(1)} BPM · Compasso 1 em ${Math.round(updated.beat_grid.downbeat_offset_seconds * 1000)} ms.`,
      );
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
      setStatusBanner('Sessão DAW (clips, mixer e grade musical) salva em disco.');
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : 'Falha ao salvar sessão.');
    } finally {
      setSaving(false);
    }
  };

  const handleSplitSelectedClip = () => {
    if (!selectedTrack || !selectedClip) return;
    const splitSample = Math.round(playheadSec * daw.sampleRate);
    const ok = store.splitClip(selectedTrack.id, selectedClip.id, splitSample);
    setStatusBanner(
      ok
        ? `Clip '${selectedClip.name}' cortado em ${formatTimecode(playheadSec)}.`
        : 'Posicione o playhead dentro do clip selecionado para cortar.',
    );
  };

  const handleNudgeSelectedClip = (deltaBeats: number) => {
    if (!selectedTrack || !selectedClip) return;
    const samplesPerBeat = (60 / (daw.present.beatGrid.bpm || 120)) * daw.sampleRate;
    const targetSample = Math.max(0, Math.round(selectedClip.start_sample + deltaBeats * samplesPerBeat));
    store.moveClip(selectedTrack.id, selectedClip.id, targetSample, daw.snapToGrid);
  };

  const handleSectionClick = (section: SongSection, setLoop: boolean) => {
    if (setLoop) {
      store.setLoop(true, section.start_seconds, section.end_seconds);
      handleSeek(section.start_seconds);
      setStatusBanner(`Loop ativado em '${section.label}' (${formatTimecode(section.start_seconds)} – ${formatTimecode(section.end_seconds)}).`);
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
    return track.waveform_peaks.length > 0 ? track.waveform_peaks : [0.2, 0.35, 0.25, 0.4];
  };

  if (loadingProject) {
    return (
      <section className="rack-panel" id="daw-loading-panel">
        <p className="empty-projects__title">Carregando estúdio multitrack DAW...</p>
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
  const loopLeftPct = daw.durationSeconds > 0 ? (daw.loopStartSeconds / daw.durationSeconds) * 100 : 0;
  const loopWidthPct =
    daw.durationSeconds > 0
      ? Math.max(1, ((daw.loopEndSeconds - daw.loopStartSeconds) / daw.durationSeconds) * 100)
      : 0;

  const beatGrid = daw.present.beatGrid;
  const timelineTrackWidthPct = daw.zoomLevel * 100;

  return (
    <div className="daw-workspace" id="daw-workspace">
      {/* Responsive Transport & Musical Brain Header */}
      <section className="rack-panel daw-transport-bar" aria-label="Controles de transporte e cérebro musical">
        <div className="daw-transport-row">
          <div className="daw-transport-group">
            <button
              id="daw-back-btn"
              type="button"
              className="btn-ghost-sm"
              onClick={onBack}
            >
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

          <div className="daw-transport-group daw-transport-controls">
            <button
              id="daw-play-btn"
              type="button"
              className={`btn-primary btn-primary--sm ${isPlaying ? 'daw-btn-active' : ''}`}
              onClick={handleTogglePlay}
            >
              {isPlaying ? '❚❚ Pausar' : '▶ Tocar'}
            </button>
            <button id="daw-stop-btn" type="button" className="btn-ghost-sm" onClick={handleStop}>
              ■ Parar
            </button>
            <span className="daw-timecode-display" ref={timecodeRef} id="daw-timecode">
              {formatTimecode(playheadSec)}
            </span>
            <button
              id="daw-loop-btn"
              type="button"
              className={`btn-ghost-sm ${daw.loopEnabled ? 'daw-toggle-on' : ''}`}
              onClick={() => store.setLoop(!daw.loopEnabled)}
              title="Ativar/desativar região de loop"
            >
              ↻ Loop
            </button>
            <button
              id="daw-metronome-btn"
              type="button"
              className={`btn-ghost-sm ${daw.metronomeEnabled ? 'daw-toggle-on' : ''}`}
              onClick={() => store.setMetronome(!daw.metronomeEnabled)}
              title="Metrônomo sincronizado à grade"
            >
              ♩ Metrônomo
            </button>
            <button
              id="daw-snap-btn"
              type="button"
              className={`btn-ghost-sm ${daw.snapToGrid ? 'daw-toggle-on' : ''}`}
              onClick={() => store.setSnapToGrid(!daw.snapToGrid)}
            >
              ⌗ Snap
            </button>
            <button
              id="daw-undo-btn"
              type="button"
              className="btn-ghost-sm"
              disabled={!store.canUndo()}
              onClick={() => store.undo()}
              title="Desfazer (Ctrl+Z)"
            >
              ↶ Desfazer
            </button>
            <button
              id="daw-redo-btn"
              type="button"
              className="btn-ghost-sm"
              disabled={!store.canRedo()}
              onClick={() => store.redo()}
              title="Refazer (Ctrl+Y)"
            >
              ↷ Refazer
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

        {/* Musical Brain Strip: BPM, Half/Double-Time, Downbeat Offset, Key, Zoom, View Switch */}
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
              title="Corrigir para metade do tempo (÷2)"
              onClick={() => void handleApplyBeatGrid({ tempo_multiplier: 0.5 })}
            >
              ÷2
            </button>
            <button
              id="daw-doubletime-btn"
              type="button"
              className="btn-ghost-sm"
              title="Corrigir para dobro do tempo (×2)"
              onClick={() => void handleApplyBeatGrid({ tempo_multiplier: 2.0 })}
            >
              ×2
            </button>
            <label className="daw-mini-field" htmlFor="daw-offset-input">
              <span>Compasso 1 (ms)</span>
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
              Aplicar Grade
            </button>
            <span className="readout-chip" id="daw-key-badge">
              <span className="led led--amber" aria-hidden="true" />
              <span>
                Tom: {beatGrid.musical_key} {beatGrid.musical_scale}
              </span>
            </span>
          </div>

          <div className="daw-brain-group">
            <div className="daw-zoom-group" role="group" aria-label="Nível de zoom da waveform">
              <span className="mono-tag">ZOOM</span>
              {[
                { val: 1, label: '1x' },
                { val: 2, label: '2x' },
                { val: 4, label: '4x' },
              ].map((z) => (
                <button
                  key={z.val}
                  id={`daw-zoom-${z.val}x`}
                  type="button"
                  className={`btn-ghost-sm ${daw.zoomLevel === z.val ? 'daw-toggle-on' : ''}`}
                  onClick={() => store.setZoomLevel(z.val)}
                >
                  {z.label}
                </button>
              ))}
            </div>

            <div className="daw-zoom-group" role="group" aria-label="Modo de visualização">
              {(
                [
                  { id: 'split', label: 'Tudo' },
                  { id: 'timeline', label: 'Timeline' },
                  { id: 'mixer', label: 'Mixer' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  id={`daw-view-${m.id}`}
                  type="button"
                  className={`btn-ghost-sm ${viewMode === m.id ? 'daw-toggle-on' : ''}`}
                  onClick={() => setViewMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Detected Song Sections */}
        {beatGrid.sections.length > 0 && (
          <div className="daw-sections-bar" id="daw-sections-bar" aria-label="Seções detectadas da música">
            <span className="mono-tag">SEÇÕES:</span>
            {beatGrid.sections.map((sec) => (
              <div key={sec.id} className="daw-section-pill" style={{ borderLeftColor: sec.color }}>
                <button
                  type="button"
                  className="daw-section-pill__jump"
                  onClick={() => handleSectionClick(sec, false)}
                  title={`Ir para ${sec.label} (Compassos ${sec.start_bar}–${sec.end_bar})`}
                >
                  <strong>{sec.label}</strong>
                  <span>
                    C{sec.start_bar}–{sec.end_bar}
                  </span>
                </button>
                <button
                  type="button"
                  className="daw-section-pill__loop"
                  onClick={() => handleSectionClick(sec, true)}
                  title={`Fazer loop em ${sec.label}`}
                  aria-label={`Loop em ${sec.label}`}
                >
                  ↻
                </button>
              </div>
            ))}
          </div>
        )}

        {statusBanner && (
          <div className="daw-status-toast" id="daw-status-toast">
            {statusBanner}
          </div>
        )}
      </section>

      {/* Selected Clip Editing Toolbar */}
      {selectedTrack && selectedClip && viewMode !== 'mixer' && (
        <section className="rack-panel daw-clip-toolbar" id="daw-clip-toolbar" aria-label="Editor do clip selecionado">
          <div className="daw-clip-toolbar__info">
            <span className="layer-color-bar" style={{ backgroundColor: selectedTrack.color }} />
            <strong>{selectedClip.name}</strong>
            <span className="mono-tag">
              Início: {formatTimecode(selectedClip.start_sample / daw.sampleRate)} · Duração:{' '}
              {(selectedClip.duration_samples / daw.sampleRate).toFixed(2)}s
            </span>
          </div>
          <div className="daw-clip-toolbar__controls">
            <button id="clip-split-btn" type="button" className="btn-ghost-sm" onClick={handleSplitSelectedClip}>
              ✂ Cortar no Playhead
            </button>
            <button type="button" className="btn-ghost-sm" onClick={() => handleNudgeSelectedClip(-1)}>
              ← -1 Batida
            </button>
            <button type="button" className="btn-ghost-sm" onClick={() => handleNudgeSelectedClip(1)}>
              +1 Batida →
            </button>
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={() => store.duplicateClip(selectedTrack.id, selectedClip.id)}
            >
              ⧉ Duplicar
            </button>
            <label className="daw-mini-field">
              <span>Ganho {selectedClip.gain_db.toFixed(1)} dB</span>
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
            <label className="daw-mini-field">
              <span>Rate {selectedClip.time_stretch_ratio.toFixed(2)}x</span>
              <input
                type="range"
                min="0.5"
                max="2.0"
                step="0.05"
                value={selectedClip.time_stretch_ratio}
                onChange={(e) =>
                  store.updateClipProps(selectedTrack.id, selectedClip.id, {
                    time_stretch_ratio: Number(e.target.value),
                  })
                }
              />
            </label>
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={() => store.deleteClip(selectedTrack.id, selectedClip.id)}
            >
              ✕ Remover
            </button>
          </div>
        </section>
      )}

      {/* Multitrack Timeline */}
      {viewMode !== 'mixer' && (
        <section className="rack-panel daw-timeline-panel" id="daw-timeline-panel" aria-label="Timeline multitrack">
          <div className="daw-timeline-scroll">
            <div className="daw-timeline-canvas" style={{ minWidth: `${timelineTrackWidthPct}%` }}>
              {/* Beat & Downbeat Ruler */}
              <div className="daw-timeline-row daw-timeline-row--ruler">
                <div className="daw-track-header daw-track-header--ruler">
                  <span className="mono-tag">FAIXAS ({daw.present.tracks.length})</span>
                  {anySoloActive && <span className="solo-active-badge">SOLO ATIVO</span>}
                </div>
                <div
                  className="daw-ruler-lane"
                  id="daw-beat-ruler"
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                    handleSeek(ratio * daw.durationSeconds);
                  }}
                >
                  {daw.loopEnabled && (
                    <div
                      className="daw-loop-band"
                      style={{ left: `${loopLeftPct}%`, width: `${loopWidthPct}%` }}
                    />
                  )}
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

              {/* 15+ Synchronized Track Lanes */}
              {daw.present.tracks.map((track) => {
                const audible = audibilityMap.get(track.id) ?? true;
                const peaks = getPeaksForZoom(track);
                const maxBars = Math.min(peaks.length, daw.zoomLevel >= 4 ? 180 : daw.zoomLevel >= 2 ? 120 : 72);
                const stride = Math.max(1, Math.floor(peaks.length / Math.max(1, maxBars)));
                const sampledPeaks: number[] = [];
                for (let i = 0; i < peaks.length; i += stride) {
                  sampledPeaks.push(peaks[i]);
                }

                return (
                  <div
                    key={track.id}
                    className={`daw-timeline-row ${!audible ? 'daw-timeline-row--silenced' : ''}`}
                    id={`daw-track-row-${track.id}`}
                  >
                    <div className="daw-track-header">
                      <span className="layer-color-bar" style={{ backgroundColor: track.color }} />
                      <div className="daw-track-header__body">
                        <span className="daw-track-name" title={track.name}>
                          {track.name}
                        </span>
                        <div className="daw-track-meter-h">
                          <div
                            className="daw-track-meter-h__fill"
                            ref={(el) => {
                              trackMeterFillRefs.current[track.id] = el;
                            }}
                          />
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
                          title="Solo (múltiplos solos suportados)"
                        >
                          S
                        </button>
                      </div>
                    </div>

                    <div
                      className="daw-track-lane"
                      onClick={(e) => {
                        if ((e.target as HTMLElement).closest('.daw-clip-block')) return;
                        const rect = e.currentTarget.getBoundingClientRect();
                        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                        handleSeek(ratio * daw.durationSeconds);
                      }}
                      onPointerMove={(e) => {
                        const drag = dragStateRef.current;
                        if (!drag || drag.trackId !== track.id) return;
                        const dx = e.clientX - drag.startClientX;
                        const deltaSamples = Math.round((dx / Math.max(1, drag.laneWidthPx)) * totalSamples);
                        store.moveClip(drag.trackId, drag.clipId, drag.initialStartSample + deltaSamples);
                      }}
                      onPointerUp={() => {
                        dragStateRef.current = null;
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

                      {track.clips.map((clip) => {
                        const rate = clip.time_stretch_ratio > 0 ? clip.time_stretch_ratio : 1;
                        const leftPct = (clip.start_sample / totalSamples) * 100;
                        const widthPct = Math.max(
                          1.2,
                          ((clip.duration_samples / rate) / totalSamples) * 100,
                        );
                        const isSelected =
                          daw.selectedTrackId === track.id && daw.selectedClipId === clip.id;

                        return (
                          <div
                            key={clip.id}
                            id={`daw-clip-${clip.id}`}
                            className={`daw-clip-block ${isSelected ? 'daw-clip-block--selected' : ''} ${clip.muted ? 'daw-clip-block--muted' : ''}`}
                            style={{
                              left: `${leftPct}%`,
                              width: `${Math.min(100 - leftPct, widthPct)}%`,
                              borderTopColor: track.color,
                            }}
                            onPointerDown={(e) => {
                              e.stopPropagation();
                              store.selectClip(track.id, clip.id);
                              const lane = e.currentTarget.parentElement;
                              if (lane) {
                                dragStateRef.current = {
                                  trackId: track.id,
                                  clipId: clip.id,
                                  startClientX: e.clientX,
                                  initialStartSample: clip.start_sample,
                                  laneWidthPx: lane.getBoundingClientRect().width,
                                };
                              }
                            }}
                          >
                            <span className="daw-clip-label">{clip.name}</span>
                            <div className="daw-clip-wave" aria-hidden="true">
                              {sampledPeaks.map((p, idx) => (
                                <span
                                  key={idx}
                                  style={{
                                    height: `${Math.max(12, Math.round(p * 100))}%`,
                                    backgroundColor: track.color,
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
          </div>
        </section>
      )}

      {/* Responsive Pro-Audio Mixer Console */}
      {viewMode !== 'timeline' && (
        <section className="rack-panel daw-mixer-panel" id="daw-mixer-panel" aria-label="Console de mixer multitrack">
          <div className="rack-header" style={{ marginBottom: 14 }}>
            <div>
              <h2 className="section-title">Console de Mixer ({daw.present.tracks.length} Canais + Master)</h2>
              <p className="section-subtitle" style={{ marginTop: 3 }}>
                Curva natural em dB, panorama estéreo, Mute/Solo múltiplos, EQ de 3 bandas, Filtro DJ bipolar e limitador suave no master.
              </p>
            </div>
            <span className="mono-tag">60 FPS METERING · SOFT LIMITER</span>
          </div>

          <div className="mixer-rack-scroll">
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

                  {/* 3-Band EQ */}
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
                        <span className="mono-val">{track.mixer[band.key] > 0 ? `+${track.mixer[band.key]}` : track.mixer[band.key]}</span>
                      </label>
                    ))}
                  </div>

                  {/* Single Bipolar DJ Filter (LPF <-> HPF) */}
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
                        store.setTrackMixer(
                          track.id,
                          { dj_filter: Number(e.target.value) },
                          false,
                        )
                      }
                      aria-label={`Filtro DJ ${track.name}`}
                    />
                  </div>

                  {/* Stereo Pan */}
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

                  {/* Mute / Solo Hardware Buttons */}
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

                  {/* Natural dB Fader + 60 fps Vertical Meter */}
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

            {/* Master Bus Channel Strip with Soft Limiter Indicator */}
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
                  onClick={() =>
                    store.setMasterMixer({ mute: !daw.present.masterMixer.mute })
                  }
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
        </section>
      )}
    </div>
  );
}
