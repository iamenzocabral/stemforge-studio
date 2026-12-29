import { useMemo, useState } from 'react';
import { mapMusicalTermPreview } from '../audio/audioMath';
import type { ExtractionBackupRecord, Track } from '../types/studio';

export interface ExtractionModalSubmit {
  prompt: string;
  label?: string;
  sourceTrackId: string;
  useLoopRegion: boolean;
  discardIfSilent: boolean;
}

interface ExtractionModalProps {
  open: boolean;
  tracks: Track[];
  initialSourceTrackId: string | null;
  loopStartSeconds: number;
  loopEndSeconds: number;
  extractionHistory: ExtractionBackupRecord[];
  busy: boolean;
  feedback: string | null;
  onClose: () => void;
  onSubmit: (payload: ExtractionModalSubmit) => void;
  onUndo: (extractionId?: string) => void;
}

const ONE_CLICK_PRESETS: Array<{ id: string; label: string; prompt: string }> = [
  { id: 'synth_lead', label: 'Synth Lead', prompt: 'synth lead melódico' },
  { id: 'pad', label: 'Pad', prompt: 'synth pad atmosfera' },
  { id: 'arpejo', label: 'Arpejo', prompt: 'arpejo sequenciado' },
  { id: 'guitar_solo', label: 'Solo de Guitarra', prompt: 'solo de guitarra' },
  { id: 'brass', label: 'Metais', prompt: 'metais brass trompete' },
  { id: 'strings', label: 'Cordas', prompt: 'cordas strings violino' },
  { id: 'adlibs', label: 'Ad-Libs', prompt: 'ad-libs vocais' },
  { id: 'risers', label: 'Risers / FX', prompt: 'risers sweeps efeitos fx' },
  { id: 'percussion', label: 'Percussões', prompt: 'percussões conga shaker' },
];

function fmtSec(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

export function ExtractionModal({
  open,
  tracks,
  initialSourceTrackId,
  loopStartSeconds,
  loopEndSeconds,
  extractionHistory,
  busy,
  feedback,
  onClose,
  onSubmit,
  onUndo,
}: ExtractionModalProps) {
  const defaultSource = useMemo(() => {
    if (initialSourceTrackId && tracks.some((t) => t.id === initialSourceTrackId)) {
      return initialSourceTrackId;
    }
    return (
      tracks.find((t) => t.role === 'other')?.id ??
      tracks.find((t) => t.is_residual)?.id ??
      tracks[0]?.id ??
      ''
    );
  }, [initialSourceTrackId, tracks]);

  const [sourceTrackId, setSourceTrackId] = useState(defaultSource);
  const [prompt, setPrompt] = useState('');
  const [selectedPresetLabel, setSelectedPresetLabel] = useState<string | undefined>(undefined);
  const [scope, setScope] = useState<'full' | 'loop'>('full');
  const [discardIfSilent, setDiscardIfSilent] = useState(false);

  if (!open) return null;

  const resolvedSource = tracks.some((t) => t.id === sourceTrackId) ? sourceTrackId : defaultSource;
  const mappedPreview = mapMusicalTermPreview(prompt);
  const loopValid = loopEndSeconds > loopStartSeconds + 0.1;

  const handlePresetClick = (preset: { label: string; prompt: string }) => {
    setPrompt(preset.prompt);
    setSelectedPresetLabel(preset.label);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || !resolvedSource) return;
    onSubmit({
      prompt: prompt.trim(),
      label: selectedPresetLabel,
      sourceTrackId: resolvedSource,
      useLoopRegion: scope === 'loop' && loopValid,
      discardIfSilent,
    });
  };

  return (
    <div
      className="modal-backdrop"
      id="extraction-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="extraction-modal-title"
      onClick={onClose}
    >
      <div className="modal-card" id="extraction-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2 className="section-title" id="extraction-modal-title">
              Extrair Nova Camada (Estágio 3 · IA Guiada por Texto)
            </h2>
            <p className="section-subtitle" style={{ marginTop: 4 }}>
              Executa em segundo plano sem interromper a reprodução e atualiza o residual por
              subtração exata com backup para desfazer.
            </p>
          </div>
          <button
            type="button"
            id="close-extraction-modal-btn"
            className="icon-btn"
            aria-label="Fechar janela de extração"
            onClick={onClose}
          >
            ✕
          </button>
        </div>

        <form onSubmit={handleSubmit} className="modal-body">
          <div className="config-group">
            <span className="config-label">Atalhos de 1 Clique</span>
            <div className="preset-chips-grid" id="extraction-preset-chips">
              {ONE_CLICK_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  id={`preset-chip-${preset.id}`}
                  type="button"
                  className={`preset-chip ${prompt === preset.prompt ? 'preset-chip--active' : ''}`}
                  onClick={() => handlePresetClick(preset)}
                  disabled={busy}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="config-group">
            <div className="config-label-row">
              <label className="config-label" htmlFor="modal-extract-prompt">
                Descrição livre (Português ou Inglês)
              </label>
              {prompt.trim() && (
                <span className="mono-tag" id="modal-term-mapping-preview">
                  Mapeado: {mappedPreview.label} · {mappedPreview.category}
                </span>
              )}
            </div>
            <input
              id="modal-extract-prompt"
              type="text"
              className="studio-input"
              placeholder="Ex.: solo de guitarra, synth lead, brass section, ad-libs, riser..."
              value={prompt}
              onChange={(e) => {
                setPrompt(e.target.value);
                setSelectedPresetLabel(undefined);
              }}
              disabled={busy}
            />
          </div>

          <div className="modal-two-col">
            <div className="config-group">
              <label className="config-label" htmlFor="modal-extract-source">
                Faixa de origem / residual
              </label>
              <select
                id="modal-extract-source"
                className="studio-select"
                value={resolvedSource}
                onChange={(e) => setSourceTrackId(e.target.value)}
                disabled={busy}
              >
                {tracks.map((trk) => (
                  <option key={trk.id} value={trk.id}>
                    {trk.name} {trk.is_residual ? '(Residual)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div className="config-group">
              <span className="config-label">Alcance da extração</span>
              <div className="segmented-control" style={{ gridTemplateColumns: '1fr 1fr' }}>
                <button
                  type="button"
                  id="modal-scope-full"
                  className={`segmented-btn ${scope === 'full' ? 'segmented-btn--active' : ''}`}
                  onClick={() => setScope('full')}
                  disabled={busy}
                >
                  Faixa Inteira
                </button>
                <button
                  type="button"
                  id="modal-scope-loop"
                  className={`segmented-btn ${scope === 'loop' ? 'segmented-btn--active' : ''}`}
                  onClick={() => setScope('loop')}
                  disabled={busy || !loopValid}
                  title={
                    loopValid
                      ? `Extrair apenas entre ${fmtSec(loopStartSeconds)} e ${fmtSec(loopEndSeconds)}`
                      : 'Defina uma região de loop na timeline primeiro'
                  }
                >
                  Região de Loop ({fmtSec(loopStartSeconds)}–{fmtSec(loopEndSeconds)})
                </button>
              </div>
            </div>
          </div>

          <label className="studio-toggle" htmlFor="modal-discard-silent">
            <input
              id="modal-discard-silent"
              type="checkbox"
              checked={discardIfSilent}
              onChange={(e) => setDiscardIfSilent(e.target.checked)}
              disabled={busy}
            />
            <span className="studio-toggle__track" aria-hidden="true" />
            <span className="studio-toggle__text">
              <strong>Descartar automaticamente se silenciosa (&lt; -48 dBFS)</strong>
              <span>Evita criar faixas vazias quando o elemento não existir no áudio selecionado.</span>
            </span>
          </label>

          {feedback && (
            <div className="daw-status-toast" id="modal-extract-feedback">
              {feedback}
            </div>
          )}

          <div className="modal-actions">
            {extractionHistory.length > 0 && (
              <button
                type="button"
                id="modal-undo-last-btn"
                className="btn-ghost-sm"
                disabled={busy}
                onClick={() => onUndo()}
              >
                ↶ Desfazer Última Extração ({extractionHistory.length})
              </button>
            )}
            <div style={{ display: 'flex', gap: 8, marginLeft: 'auto' }}>
              <button type="button" className="btn-ghost-sm" onClick={onClose}>
                Fechar
              </button>
              <button
                type="submit"
                id="modal-submit-extract-btn"
                className="btn-primary btn-primary--sm"
                disabled={busy || !prompt.trim() || !resolvedSource}
              >
                {busy ? 'Extraindo em segundo plano...' : 'Extrair Camada'}
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
