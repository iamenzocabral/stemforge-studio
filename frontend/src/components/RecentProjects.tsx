import { useEffect, useRef, useState } from 'react';
import { getAudioStreamUrl } from '../services/api';
import type { ProjectStatus, ProjectSummary } from '../types/studio';

interface RecentProjectsProps {
  projects: ProjectSummary[];
  loading: boolean;
  onDeleteProject: (projectId: string) => void;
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

export function RecentProjects({ projects, loading, onDeleteProject }: RecentProjectsProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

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

  const togglePlay = async (project: ProjectSummary) => {
    const audio = audioRef.current;
    if (!audio) return;

    if (activeProjectId === project.id) {
      if (isPlaying) {
        audio.pause();
      } else {
        try {
          await audio.play();
        } catch {
          // Ignore autoplay restriction errors
        }
      }
      return;
    }

    audio.pause();
    audio.src = getAudioStreamUrl(project.id);
    setActiveProjectId(project.id);
    setCurrentTime(0);
    setDuration(project.duration_seconds);

    try {
      await audio.play();
    } catch {
      // Playback may require direct user interaction
    }
  };

  const handleSeek = (project: ProjectSummary, ratio: number) => {
    const audio = audioRef.current;
    if (!audio) return;
    const clamped = Math.max(0, Math.min(1, ratio));

    if (activeProjectId !== project.id) {
      audio.src = getAudioStreamUrl(project.id);
      setActiveProjectId(project.id);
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

  const handleDelete = (projectId: string) => {
    if (activeProjectId === projectId && audioRef.current) {
      audioRef.current.pause();
      audioRef.current.src = '';
      setActiveProjectId(null);
      setIsPlaying(false);
      setCurrentTime(0);
    }
    onDeleteProject(projectId);
  };

  return (
    <section className="rack-panel" id="recent-projects-panel" aria-labelledby="recent-projects-heading">
      <div className="rack-header">
        <div>
          <h2 className="section-title" id="recent-projects-heading">
            Projetos Recentes
          </h2>
          <p className="section-subtitle" style={{ marginTop: 4 }}>
            Pré-escuta imediata via streaming parcial sob demanda (HTTP 206 Range).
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
            iniciar sua primeira sessão.
          </p>
        </div>
      ) : (
        <div className="projects-list" id="recent-projects-list">
          {projects.map((project) => {
            const isActive = activeProjectId === project.id;
            const activeDuration = isActive && duration > 0 ? duration : project.duration_seconds;
            const progressRatio =
              isActive && activeDuration > 0 ? Math.min(1, currentTime / activeDuration) : 0;
            const bars =
              project.waveform_peaks.length > 0
                ? project.waveform_peaks.slice(0, 64)
                : Array.from({ length: 48 }, (_, i) => 0.18 + ((i * 7) % 10) * 0.04);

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
                        </>
                      )}
                    </div>
                  </div>

                  <div className="project-row__actions">
                    <span className={`status-badge status-badge--${project.status}`}>
                      {formatStatusLabel(project.status)}
                    </span>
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
                      className={`play-btn ${isActive && isPlaying ? 'play-btn--playing' : ''}`}
                      aria-label={isActive && isPlaying ? `Pausar ${project.name}` : `Reproduzir ${project.name}`}
                      onClick={() => void togglePlay(project)}
                    >
                      {isActive && isPlaying ? (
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
                        const played = isActive && barRatio <= progressRatio;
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
                      {isActive ? formatDuration(currentTime) : '00:00.0'} /{' '}
                      {formatDuration(project.duration_seconds)}
                    </span>
                  </div>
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
