import { useEffect, useRef, useState } from 'react';
import {
  extractLayerOnDemand,
  fetchProject,
  getAudioStreamUrl,
  undoExtraction,
} from '../services/api';
import type { Project, ProjectStatus, ProjectSummary, Track } from '../types/studio';

interface RecentProjectsProps {
  projects: ProjectSummary[];
  loading: boolean;
  refreshToken: number;
  onOpenDaw: (projectId: string) => void;
  onDeleteProject: (projectId: string) => void;
  onProjectMutated: () => void;
}

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '00:00.0';
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${String(mins).padStart(2, '0')}:${secs < 10 ? '0' : ''}${secs.toFixed(1)}`;
}

function formatStatusLabel(status: ProjectStatus): string {
  switch (status) {
    case 'ready':
      return 'Pronto';
    case 'processing':
      return 'Processando';
    case 'queued':
      return 'Na fila';
    case 'error':
      return 'Erro';
  }
}

const PROFILE_LABELS: Record<string, string> = {
  fast: 'Rápido',
  balanced: 'Equilibrado',
  maximum: 'Máximo',
};

export function RecentProjects({
  projects,
  loading,
  refreshToken,
  onOpenDaw,
  onDeleteProject,
  onProjectMutated,
}: RecentProjectsProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [activeAudioKey, setActiveAudioKey] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  // Expanded project layer inspector + on-demand Stage 3 extraction controls
  const [expandedProjectId, setExpandedProjectId] = useState<string | null>(null);
  const [expandedDetail, setExpandedDetail] = useState<Project | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [extractPrompt, setExtractPrompt] = useState('');
  const [extractSourceTrackId, setExtractSourceTrackId] = useState<string>('');
  const [extractStartSec, setExtractStartSec] = useState('');
  const [extractEndSec, setExtractEndSec] = useState('');
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState(false);

  useEffect(() => {
    const audio = new Audio();
    audio.preload = 'metadata';
    audioRef.current = audio;

    const handleTimeUpdate = () => setCurrentTime(audio.currentTime || 0);
    const handleLoadedMetadata = () => setDuration(audio.duration || 0);
    const handleEnded = () => {
      setIsPlaying(false);
      setCurrentTime(0);
    };
    const handlePause = () => setIsPlaying(false);
    const handlePlay = () => setIsPlaying(true);

    audio.addEventListener('timeupdate', handleTimeUpdate);
    audio.addEventListener('loadedmetadata', handleLoadedMetadata);
    audio.addEventListener('ended', handleEnded);
    audio.addEventListener('pause', handlePause);
    audio.addEventListener('play', handlePlay);

    return () => {
      audio.pause();
      audio.removeEventListener('timeupdate', handleTimeUpdate);
      audio.removeEventListener('loadedmetadata', handleLoadedMetadata);
      audio.removeEventListener('ended', handleEnded);
      audio.removeEventListener('pause', handlePause);
      audio.removeEventListener('play', handlePlay);
      audio.src = '';
    };
  }, []);

  // Reload expanded project detail whenever WebSocket broadcasts completion/refresh
  useEffect(() => {
    if (!expandedProjectId) return;
    let cancelled = false;
    setDetailLoading(true);
    void fetchProject(expandedProjectId)
      .then((proj) => {
        if (cancelled) return;
        setExpandedDetail(proj);
        if (!extractSourceTrackId || !proj.tracks.some((t) => t.id === extractSourceTrackId)) {
          const defaultSource =
            proj.tracks.find((t) => t.role === 'other') ??
            proj.tracks.find((t) => t.is_residual) ??
            proj.tracks[0];
          if (defaultSource) {
            setExtractSourceTrackId(defaultSource.id);
          }
        }
      })
      .catch(() => {
        if (!cancelled) setExpandedDetail(null);
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [expandedProjectId, refreshToken, extractSourceTrackId]);

  const togglePlayStream = async (projectId: string, expectedDuration: number, trackId?: string) => {
    const audio = audioRef.current;
    if (!audio) return;
    const key = trackId ? `${projectId}:${trackId}` : projectId;

    if (activeAudioKey === key) {
      if (isPlaying) {
        audio.pause();
      } else {
        try {
          await audio.play();
        } catch {
          // ignore autoplay restriction
        }
      }
      return;
    }

    audio.pause();
    audio.src = getAudioStreamUrl(projectId, trackId);
    setActiveAudioKey(key);
    setCurrentTime(0);
    setDuration(expectedDuration);

    try {
      await audio.play();
    } catch {
      // ignore autoplay restriction
    }
  };

  const handleSeek = (project: ProjectSummary, ratio: number) => {
    const audio = audioRef.current;
    if (!audio) return;
    const clamped = Math.max(0, Math.min(1, ratio));

    if (activeAudioKey !== project.id) {
      audio.src = getAudioStreamUrl(project.id);
      setActiveAudioKey(project.id);
      setDuration(project.duration_seconds);
      audio.onloadedmetadata = () => {
        const targetTime = clamped * (audio.duration || project.duration_seconds);
        audio.currentTime = targetTime;
        setCurrentTime(targetTime);
        void audio.play().catch(() => {});
        audio.onloadedmetadata = null;
      };
      return;
    }

    const total = audio.duration || project.duration_seconds;
    if (total > 0) {
      audio.currentTime = clamped * total;
      setCurrentTime(clamped * total);
    }
  };

  const handleToggleExpand = (projectId: string) => {
    setActionMessage(null);
    if (expandedProjectId === projectId) {
      setExpandedProjectId(null);
      setExpandedDetail(null);
      setExtractSourceTrackId('');
    } else {
      setExpandedProjectId(projectId);
      setExtractSourceTrackId('');
    }
  };

  const handleExtractSubmit = async (projectId: string) => {
    if (!extractPrompt.trim()) return;
    setActionBusy(true);
    setActionMessage(null);
    try {
      const startVal = extractStartSec.trim() !== '' ? Number(extractStartSec) : undefined;
      const endVal = extractEndSec.trim() !== '' ? Number(extractEndSec) : undefined;
      const res = await extractLayerOnDemand(projectId, {
        prompt: extractPrompt.trim(),
        source_track_id: extractSourceTrackId || undefined,
        start_seconds: Number.isFinite(startVal) ? startVal : undefined,
        end_seconds: Number.isFinite(endVal) ? endVal : undefined,
        discard_if_silent: true,
        silence_threshold_dbfs: -48.0,
      });
      setExtractPrompt('');
      setActionMessage(res.message);
    } catch (err) {
      setActionMessage(err instanceof Error ? err.message : 'Erro ao solicitar extração.');
    } finally {
      setActionBusy(false);
    }
  };

  const handleUndo = async (projectId: string, extractionId?: string) => {
    setActionBusy(true);
    setActionMessage(null);
    try {
      const res = await undoExtraction(projectId, extractionId);
      setExpandedDetail(res.project);
      setActionMessage(res.message);
      onProjectMutated();
    } catch (err) {
      setActionMessage(err instanceof Error ? err.message : 'Erro ao desfazer extração.');
    } finally {
      setActionBusy(false);
    }
  };

  const handleDelete = (projectId: string) => {
    if (activeAudioKey?.startsWith(projectId) && audioRef.current) {
      audioRef.current.pause();
      audioRef.current.src = '';
      setActiveAudioKey(null);
      setIsPlaying(false);
      setCurrentTime(0);
    }
    if (expandedProjectId === projectId) {
      setExpandedProjectId(null);
      setExpandedDetail(null);
    }
    onDeleteProject(projectId);
  };

  const renderLayerTree = (detail: Project) => {
    const nonMaster = detail.tracks.filter((t) => t.role !== 'master');
    const stage1 = nonMaster.filter((t) => t.stage === 1);
    const childrenByParent = new Map<string, Track[]>();
    for (const trk of nonMaster) {
      if (trk.parent_track_id) {
        const list = childrenByParent.get(trk.parent_track_id) ?? [];
        list.push(trk);
        childrenByParent.set(trk.parent_track_id, list);
      }
    }

    const latestExtractionIdBySource = new Map<string, string>();
    for (const rec of detail.extraction_history) {
      latestExtractionIdBySource.set(rec.source_track_id, rec.extraction_id);
    }

    const renderTrackItem = (track: Track, nested: boolean) => {
      const key = `${detail.id}:${track.id}`;
      const playingThis = activeAudioKey === key && isPlaying;
      const canUndoThis =
        Boolean(track.extraction_id) &&
        track.parent_track_id != null &&
        latestExtractionIdBySource.get(track.parent_track_id) === track.extraction_id;

      return (
        <div
          key={track.id}
          className={`layer-row ${nested ? 'layer-row--nested' : ''}`}
          id={`layer-row-${track.id}`}
        >
          <button
            type="button"
            className={`layer-play-btn ${playingThis ? 'layer-play-btn--playing' : ''}`}
            aria-label={`Ouvir camada ${track.name}`}
            onClick={() => void togglePlayStream(detail.id, detail.duration_seconds, track.id)}
          >
            {playingThis ? '❚❚' : '▶'}
          </button>

          <span className="layer-color-bar" style={{ backgroundColor: track.color }} aria-hidden="true" />

          <div className="layer-info">
            <div className="layer-name-row">
              <span className="layer-name">{track.name}</span>
              <span className="layer-tag">E{track.stage}</span>
              {track.crossover_hz && <span className="layer-tag">FL {Math.round(track.crossover_hz)} Hz</span>}
              {track.dereverb_applied && <span className="layer-tag">DEREVERB</span>}
              {track.is_residual && <span className="layer-tag layer-tag--residual">RESÍDUO</span>}
              {track.source_prompt && <span className="layer-tag">“{track.source_prompt}”</span>}
            </div>
            <div className="layer-meta">
              <span>{track.num_samples.toLocaleString('pt-BR')} samples</span>
              <span>·</span>
              <span>RMS {track.rms_dbfs.toFixed(1)} dBFS</span>
              {track.extraction_region && (
                <>
                  <span>·</span>
                  <span>
                    Trecho {track.extraction_region.start_seconds.toFixed(2)}s–
                    {track.extraction_region.end_seconds.toFixed(2)}s
                  </span>
                </>
              )}
            </div>
          </div>

          {canUndoThis && track.extraction_id && (
            <button
              type="button"
              id={`undo-extraction-${track.extraction_id}`}
              className="btn-ghost-sm"
              disabled={actionBusy}
              onClick={() => void handleUndo(detail.id, track.extraction_id!)}
            >
              Desfazer
            </button>
          )}
        </div>
      );
    };

    const selectableSources = nonMaster.filter((t) => t.is_leaf);

    return (
      <div className="layers-drawer" id={`layers-drawer-${detail.id}`}>
        <div className="layers-drawer__header">
          <span className="mono-tag">
            ARQUITETURA DE CAMADAS · {nonMaster.filter((t) => t.is_leaf).length} ATIVAS / {nonMaster.length} TOTAIS
          </span>
          {detail.extraction_history.length > 0 && (
            <button
              type="button"
              id={`undo-latest-${detail.id}`}
              className="btn-ghost-sm"
              disabled={actionBusy}
              onClick={() => void handleUndo(detail.id)}
            >
              Desfazer Última Extração
            </button>
          )}
        </div>

        <div className="layers-list">
          {stage1.map((macro) => {
            const subs = childrenByParent.get(macro.id) ?? [];
            return (
              <div key={macro.id} className="layer-group">
                {renderTrackItem(macro, false)}
                {subs.map((sub) => renderTrackItem(sub, true))}
              </div>
            );
          })}
        </div>

        {detail.discarded_layers.length > 0 && (
          <div className="discarded-note">
            <strong>Camadas silenciosas descartadas (&lt; -48 dBFS):</strong>{' '}
            {detail.discarded_layers.map((d) => `${d.label} (${d.rms_dbfs.toFixed(1)} dBFS)`).join(', ')}
          </div>
        )}

        <div className="extract-console" aria-label="Extração sob demanda por texto">
          <div className="extract-console__title">Extração Sob Demanda (Estágio 3 · Subtração Exata)</div>
          <div className="extract-console__row">
            <input
              id={`extract-prompt-${detail.id}`}
              type="text"
              className="studio-input"
              placeholder="Ex.: lead melódico, cordas, metais, pad, riser fx..."
              value={extractPrompt}
              onChange={(e) => setExtractPrompt(e.target.value)}
              disabled={actionBusy}
            />
            <select
              id={`extract-source-${detail.id}`}
              className="studio-select"
              value={extractSourceTrackId}
              onChange={(e) => setExtractSourceTrackId(e.target.value)}
              disabled={actionBusy}
              aria-label="Faixa de origem ou residual"
            >
              {selectableSources.map((src) => (
                <option key={src.id} value={src.id}>
                  Origem: {src.name}
                </option>
              ))}
            </select>
          </div>
          <div className="extract-console__row extract-console__row--region">
            <input
              id={`extract-start-${detail.id}`}
              type="number"
              step="0.1"
              min="0"
              className="studio-input studio-input--sm"
              placeholder="Início (s) opcional"
              value={extractStartSec}
              onChange={(e) => setExtractStartSec(e.target.value)}
              disabled={actionBusy}
            />
            <input
              id={`extract-end-${detail.id}`}
              type="number"
              step="0.1"
              min="0"
              className="studio-input studio-input--sm"
              placeholder="Fim (s) opcional"
              value={extractEndSec}
              onChange={(e) => setExtractEndSec(e.target.value)}
              disabled={actionBusy}
            />
            <button
              id={`extract-submit-${detail.id}`}
              type="button"
              className="btn-primary btn-primary--sm"
              disabled={actionBusy || !extractPrompt.trim()}
              onClick={() => void handleExtractSubmit(detail.id)}
            >
              {actionBusy ? 'Extraindo...' : 'Extrair Camada'}
            </button>
          </div>
          {actionMessage && <p className="extract-feedback">{actionMessage}</p>}
        </div>
      </div>
    );
  };

  return (
    <section className="rack-panel" id="recent-projects-panel" aria-labelledby="recent-projects-heading">
      <div className="rack-header">
        <div>
          <h2 className="section-title" id="recent-projects-heading">
            Projetos Recentes
          </h2>
          <p className="section-subtitle" style={{ marginTop: 4 }}>
            Pré-escuta imediata via HTTP 206 Range, inspeção de 12+ camadas e extração sob demanda.
          </p>
        </div>
        <span className="mono-tag">{projects.length} SESSÕES</span>
      </div>

      {loading ? (
        <div className="empty-projects">
          <p className="empty-projects__title">Carregando biblioteca do estúdio...</p>
        </div>
      ) : projects.length === 0 ? (
        <div className="empty-projects" id="empty-projects-state">
          <svg
            width="28"
            height="28"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
            style={{ color: 'var(--text-muted)' }}
            aria-hidden="true"
          >
            <path d="M9 18V5l12-2v13" />
            <circle cx="6" cy="18" r="3" />
            <circle cx="18" cy="16" r="3" />
          </svg>
          <p className="empty-projects__title">Nenhum projeto no estúdio ainda</p>
          <p className="empty-projects__desc">
            Arraste um arquivo WAV, MP3 ou FLAC no painel ao lado para padronizá-lo em 44.1 kHz / 24-bit e
            decompor todas as suas camadas sonoras.
          </p>
        </div>
      ) : (
        <div className="projects-list" id="recent-projects-list">
          {projects.map((project) => {
            const isMasterActive = activeAudioKey === project.id;
            const activeDuration = isMasterActive && duration > 0 ? duration : project.duration_seconds;
            const progressRatio =
              isMasterActive && activeDuration > 0 ? Math.min(1, currentTime / activeDuration) : 0;
            const bars =
              project.waveform_peaks.length > 0
                ? project.waveform_peaks.slice(0, 64)
                : Array.from({ length: 48 }, (_, i) => 0.18 + ((i * 7) % 10) * 0.04);
            const isExpanded = expandedProjectId === project.id;

            return (
              <article key={project.id} className="project-row" id={`project-card-${project.id}`}>
                <div className="project-row__top">
                  <div className="project-row__title-group">
                    <h3 className="project-row__name" title={project.original_filename}>
                      {project.name}
                    </h3>
                    <div className="project-row__specs">
                      <span>{project.original_format}</span>
                      <span>·</span>
                      <span>
                        {(project.sample_rate / 1000).toFixed(1)} kHz / {project.bit_depth}-bit
                      </span>
                      {project.num_samples > 0 && (
                        <>
                          <span>·</span>
                          <span>{project.num_samples.toLocaleString('pt-BR')} samples</span>
                        </>
                      )}
                      {project.status === 'ready' && (
                        <>
                          <span>·</span>
                          <span>{Math.round(project.bpm)} BPM</span>
                          <span>·</span>
                          <span>
                            {project.musical_key} {project.musical_scale}
                          </span>
                          {project.leaf_track_count > 0 && (
                            <>
                              <span>·</span>
                              <span style={{ color: 'var(--accent-amber)' }}>
                                {project.leaf_track_count} camadas ({PROFILE_LABELS[project.separation_profile] ?? project.separation_profile})
                              </span>
                            </>
                          )}
                        </>
                      )}
                    </div>
                  </div>

                  <div className="project-row__actions">
                    <span className={`status-badge status-badge--${project.status}`}>
                      {formatStatusLabel(project.status)}
                    </span>
                    {project.status === 'ready' && (
                      <button
                        type="button"
                        id={`open-daw-${project.id}`}
                        className="btn-primary btn-primary--sm"
                        onClick={() => onOpenDaw(project.id)}
                      >
                        Abrir na DAW
                      </button>
                    )}
                    {project.status === 'ready' && project.leaf_track_count > 0 && (
                      <button
                        type="button"
                        id={`expand-layers-${project.id}`}
                        className="btn-ghost-sm"
                        onClick={() => handleToggleExpand(project.id)}
                      >
                        {isExpanded ? 'Ocultar Camadas' : `Camadas (${project.leaf_track_count})`}
                      </button>
                    )}
                    <button
                      type="button"
                      id={`delete-project-${project.id}`}
                      className="icon-btn icon-btn--danger"
                      title="Remover projeto do estúdio"
                      aria-label={`Remover projeto ${project.name}`}
                      onClick={() => handleDelete(project.id)}
                    >
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <polyline points="3 6 5 6 21 6" />
                        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
                        <path d="M10 11v6M14 11v6" />
                      </svg>
                    </button>
                  </div>
                </div>

                {project.status === 'ready' && (
                  <div className="waveform-deck">
                    <button
                      type="button"
                      id={`play-project-${project.id}`}
                      className={`play-btn ${isMasterActive && isPlaying ? 'play-btn--playing' : ''}`}
                      aria-label={isMasterActive && isPlaying ? `Pausar ${project.name}` : `Reproduzir ${project.name}`}
                      onClick={() => void togglePlayStream(project.id, project.duration_seconds)}
                    >
                      {isMasterActive && isPlaying ? (
                        <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                          <rect x="6" y="4" width="4" height="16" rx="1" />
                          <rect x="14" y="4" width="4" height="16" rx="1" />
                        </svg>
                      ) : (
                        <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                          <polygon points="6,4 20,12 6,20" />
                        </svg>
                      )}
                    </button>

                    <div
                      className="waveform-bars"
                      role="slider"
                      tabIndex={0}
                      aria-label={`Linha do tempo de pré-escuta de ${project.name}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={Math.round(progressRatio * 100)}
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const ratio = (e.clientX - rect.left) / rect.width;
                        handleSeek(project, ratio);
                      }}
                    >
                      {bars.map((peak, idx) => {
                        const barRatio = idx / bars.length;
                        const played = isMasterActive && barRatio <= progressRatio;
                        const heightPct = Math.max(14, Math.round(peak * 100));
                        return (
                          <span
                            key={idx}
                            className={`waveform-bar ${played ? 'waveform-bar--played' : ''}`}
                            style={{ height: `${heightPct}%` }}
                          />
                        );
                      })}
                    </div>

                    <span className="timecode">
                      {isMasterActive ? formatDuration(currentTime) : '00:00.0'} /{' '}
                      {formatDuration(project.duration_seconds)}
                    </span>
                  </div>
                )}

                {isExpanded && (
                  detailLoading && !expandedDetail ? (
                    <p className="extract-feedback">Carregando árvore de camadas...</p>
                  ) : expandedDetail ? (
                    renderLayerTree(expandedDetail)
                  ) : null
                )}

                {project.status === 'error' && project.error_message && (
                  <p className="project-error-note">{project.error_message}</p>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
