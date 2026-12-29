import { useEffect, useRef, useState } from 'react';
import { fetchExportStatus, startProjectExport } from '../services/api';
import type {
  BeatGrid,
  ExportFormat,
  ExportMode,
  ExportResult,
  JobProgressEvent,
  MixerChannelState,
  Track,
} from '../types/studio';

interface ExportModalProps {
  open: boolean;
  projectId: string;
  projectName: string;
  tracks: Track[];
  masterMixer: MixerChannelState;
  beatGrid: BeatGrid;
  loopStartSeconds: number;
  loopEndSeconds: number;
  globalSpeedRatio: number;
  latestJobEvent: JobProgressEvent | null;
  onClose: () => void;
}

const MODE_OPTIONS: Array<{ id: ExportMode; title: string; desc: string }> = [
  {
    id: 'full_mix',
    title: 'Mixagem Completa do Remix',
    desc: 'Reconstrução fiel da timeline inteira com EQ, filtros, fades, Mute/Solo e limitador -1.0 dBTP.',
  },
  {
    id: 'loop_region',
    title: 'Apenas Região de Loop',
    desc: 'Exporta exatamente o trecho selecionado na barra de loop pronto para samplers ou DJs.',
  },
  {
    id: 'stems_zip',
    title: 'Pacote de Faixas Ativas (.ZIP)',
    desc: 'Cada faixa ativa renderizada separadamente com cortes e reorganizações + manifesto para outras DAWs.',
  },
];

const FORMAT_OPTIONS: Array<{ id: ExportFormat; label: string; detail: string }> = [
  { id: 'wav24', label: 'WAV 24-bit', detail: '44.1 kHz · Master de estúdio' },
  { id: 'flac', label: 'FLAC', detail: 'Lossless 24-bit compactado' },
  { id: 'mp3_320', label: 'MP3 320 kbps', detail: 'Máxima compatibilidade' },
];

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function fmtSec(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

function triggerBrowserDownload(url: string, filename: string): void {
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
}

export function ExportModal({
  open,
  projectId,
  projectName,
  tracks,
  masterMixer,
  beatGrid,
  loopStartSeconds,
  loopEndSeconds,
  globalSpeedRatio,
  latestJobEvent,
  onClose,
}: ExportModalProps) {
  const [mode, setMode] = useState<ExportMode>('full_mix');
  const [format, setFormat] = useState<ExportFormat>('wav24');
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeExportId, setActiveExportId] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [stageLabel, setStageLabel] = useState('');
  const [statusMsg, setStatusMsg] = useState('');
  const [completedResult, setCompletedResult] = useState<ExportResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const downloadedIdRef = useRef<string | null>(null);

  const loopValid = loopEndSeconds > loopStartSeconds + 0.1;

  // Listen to real-time WebSocket progress events matching activeJobId
  useEffect(() => {
    if (!activeJobId || !latestJobEvent || latestJobEvent.job_id !== activeJobId) {
      return;
    }
    setProgress(latestJobEvent.progress);
    setStageLabel(latestJobEvent.stage_label);
    setStatusMsg(latestJobEvent.message);

    if (latestJobEvent.stage === 'completed' && latestJobEvent.export_result) {
      const res = latestJobEvent.export_result;
      setCompletedResult(res);
      setBusy(false);
      if (downloadedIdRef.current !== res.export_id && res.download_url) {
        downloadedIdRef.current = res.export_id;
        triggerBrowserDownload(res.download_url, res.filename);
      }
    } else if (latestJobEvent.stage === 'failed') {
      setErrorMsg(latestJobEvent.message || 'Erro durante a renderização.');
      setBusy(false);
    }
  }, [activeJobId, latestJobEvent]);

  // Safety fallback poller in case a WebSocket frame was missed during fast local renders
  useEffect(() => {
    if (!busy || !activeExportId) return;
    const timer = window.setInterval(() => {
      void fetchExportStatus(projectId, activeExportId)
        .then((res) => {
          if (res.status === 'completed') {
            setProgress(100);
            setStageLabel('Exportação concluída e pronta para download');
            setCompletedResult(res);
            setBusy(false);
            if (downloadedIdRef.current !== res.export_id && res.download_url) {
              downloadedIdRef.current = res.export_id;
              triggerBrowserDownload(res.download_url, res.filename);
            }
          } else if (res.status === 'error') {
            setErrorMsg(res.error_message || 'Falha na renderização.');
            setBusy(false);
          }
        })
        .catch(() => {});
    }, 600);
    return () => window.clearInterval(timer);
  }, [busy, activeExportId, projectId]);

  if (!open) return null;

  const handleStartExport = async () => {
    setErrorMsg(null);
    setCompletedResult(null);
    setProgress(5);
    setStageLabel('Iniciando renderização em float64...');
    setStatusMsg('Preparando timeline e limitador true-peak em -1.0 dBTP.');
    setBusy(true);

    try {
      const started = await startProjectExport(projectId, {
        mode,
        format,
        loop_start_seconds: mode === 'loop_region' ? loopStartSeconds : undefined,
        loop_end_seconds: mode === 'loop_region' ? loopEndSeconds : undefined,
        global_speed_ratio: globalSpeedRatio,
        tracks,
        master_mixer: masterMixer,
        beat_grid: beatGrid,
      });
      setActiveJobId(started.job_id);
      setActiveExportId(started.export_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro ao iniciar exportação.');
      setBusy(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      id="export-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-modal-title"
      onClick={() => !busy && onClose()}
    >
      <div className="modal-card" id="export-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2 className="section-title" id="export-modal-title">
              Exportar Remix — {projectName}
            </h2>
            <p className="section-subtitle" style={{ marginTop: 4 }}>
              Renderização em alta precisão (`float64`) com limitador true-peak suave em -1.0 dBTP e
              download automático.
            </p>
          </div>
          <button
            type="button"
            id="close-export-modal-btn"
            className="icon-btn"
            aria-label="Fechar janela de exportação"
            disabled={busy}
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <div className="modal-body">
          <div className="config-group">
            <span className="config-label">Modalidade de Exportação</span>
            <div className="export-mode-list" role="radiogroup" aria-label="Modalidade de exportação">
              {MODE_OPTIONS.map((opt) => {
                const disabled = busy || (opt.id === 'loop_region' && !loopValid);
                return (
                  <button
                    key={opt.id}
                    id={`export-mode-${opt.id}`}
                    type="button"
                    role="radio"
                    aria-checked={mode === opt.id}
                    disabled={disabled}
                    className={`export-mode-card ${mode === opt.id ? 'export-mode-card--active' : ''}`}
                    onClick={() => setMode(opt.id)}
                  >
                    <strong>
                      {opt.title}
                      {opt.id === 'loop_region' && loopValid
                        ? ` (${fmtSec(loopStartSeconds)} – ${fmtSec(loopEndSeconds)})`
                        : ''}
                    </strong>
                    <span>{opt.desc}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="config-group">
            <span className="config-label">Formato de Áudio</span>
            <div className="segmented-control" role="radiogroup" aria-label="Formato de exportação">
              {FORMAT_OPTIONS.map((fmt) => (
                <button
                  key={fmt.id}
                  id={`export-format-${fmt.id}`}
                  type="button"
                  role="radio"
                  aria-checked={format === fmt.id}
                  disabled={busy}
                  className={`segmented-btn ${format === fmt.id ? 'segmented-btn--active' : ''}`}
                  onClick={() => setFormat(fmt.id)}
                >
                  {fmt.label}
                </button>
              ))}
            </div>
            <span className="mono-tag">
              {FORMAT_OPTIONS.find((f) => f.id === format)?.detail} · Master True-Peak Ceiling: -1.0 dBTP ·
              Andamento Global: {globalSpeedRatio.toFixed(2)}x
            </span>
          </div>

          {(busy || completedResult) && (
            <div className="export-progress-box" id="export-progress-box" aria-live="polite">
              <div className="progress-meta">
                <span className="progress-stage-label" id="export-stage-label">
                  {stageLabel || 'Renderizando...'}
                </span>
                <span
                  id="export-progress-percent"
                  className={`progress-percent ${completedResult ? 'progress-percent--done' : ''}`}
                >
                  {progress}%
                </span>
              </div>
              <div className="meter-track" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}>
                <div
                  className={`meter-fill ${completedResult ? 'meter-fill--done' : ''}`}
                  style={{ width: `${progress}%` }}
                />
              </div>
              {statusMsg && <p className="progress-message">{statusMsg}</p>}

              {completedResult && (
                <div className="export-result-summary" id="export-result-summary">
                  <div className="inspector-kv">
                    <span>Arquivo: {completedResult.filename}</span>
                    <span>Tamanho: {fmtBytes(completedResult.file_size_bytes)}</span>
                    <span>Duração: {completedResult.duration_seconds.toFixed(2)}s</span>
                    <span>True Peak: {completedResult.true_peak_dbtp.toFixed(2)} dBTP</span>
                    <span>Faixas ativas: {completedResult.exported_tracks.length}</span>
                  </div>
                  <a
                    id="export-download-link"
                    href={completedResult.download_url}
                    download={completedResult.filename}
                    className="btn-primary btn-primary--sm"
                    style={{ textDecoration: 'none', alignSelf: 'flex-start' }}
                  >
                    ↓ Baixar {completedResult.filename}
                  </a>
                </div>
              )}
            </div>
          )}

          {errorMsg && (
            <div className="inline-error" id="export-error-message" role="alert">
              {errorMsg}
            </div>
          )}

          <div className="modal-actions">
            <div style={{ display: 'flex', gap: 8, marginLeft: 'auto' }}>
              <button type="button" className="btn-ghost-sm" disabled={busy} onClick={onClose}>
                Fechar
              </button>
              <button
                id="start-export-btn"
                type="button"
                className="btn-primary btn-primary--sm"
                disabled={busy}
                onClick={() => void handleStartExport()}
              >
                {busy ? `Renderizando (${progress}%)...` : 'Renderizar e Baixar'}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
