import { useRef, useState } from 'react';
import type { UploadOptions } from '../services/api';
import type { SeparationProfile } from '../types/studio';

interface UploadDropzoneProps {
  isUploading: boolean;
  supportedFormats: string[];
  onFileSelected: (file: File, options: UploadOptions) => void;
  errorMessage: string | null;
}

const ACCEPTED_EXTENSIONS = ['.wav', '.mp3', '.flac'];

const PROFILE_OPTIONS: Array<{ id: SeparationProfile; label: string; hint: string }> = [
  { id: 'fast', label: 'Rápido', hint: 'Passagem ágil em 6 stems + sub-camadas' },
  { id: 'balanced', label: 'Equilibrado', hint: 'Melhor relação fidelidade/velocidade' },
  { id: 'maximum', label: 'Máximo', hint: 'Refinamento máximo e ensemble' },
];

export function UploadDropzone({
  isUploading,
  supportedFormats,
  onFileSelected,
  errorMessage,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [profile, setProfile] = useState<SeparationProfile>('balanced');
  const [dereverbVocals, setDereverbVocals] = useState(false);
  const [deepSynthDecomposition, setDeepSynthDecomposition] = useState(true);

  const buildOptions = (): UploadOptions => ({
    autoSeparate: true,
    profile,
    dereverbVocals,
    deepSynthDecomposition,
  });

  const validateAndEmit = (file: File) => {
    const lower = file.name.toLowerCase();
    const isValid = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!isValid) {
      setLocalError('Formato não suportado. Selecione ou arraste um arquivo WAV, MP3 ou FLAC.');
      return;
    }
    setLocalError(null);
    onFileSelected(file, buildOptions());
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isUploading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (isUploading) return;
    const file = e.dataTransfer.files?.[0];
    if (file) {
      validateAndEmit(file);
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      validateAndEmit(file);
    }
    e.target.value = '';
  };

  const displayedError = localError || errorMessage;

  return (
    <section className="rack-panel" aria-labelledby="studio-upload-heading">
      <div>
        <h1 className="hero-title" id="studio-upload-heading">
          Novo Projeto de Separação
        </h1>
        <p className="section-subtitle">
          Pipeline em 3 estágios: 6 stems macro, sub-separação automática (vocais, bateria com
          resíduo e baixo fase linear em 90 Hz) e extração guiada por texto com conservação de energia.
        </p>
      </div>

      <div className="pipeline-config-block" aria-label="Configurações do pipeline de separação">
        <div className="config-group">
          <div className="config-label-row">
            <span className="config-label">Perfil de Separação (Estágio 1)</span>
            <span className="mono-tag">
              {PROFILE_OPTIONS.find((p) => p.id === profile)?.hint}
            </span>
          </div>
          <div className="segmented-control" role="radiogroup" aria-label="Perfil de separação">
            {PROFILE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                id={`profile-btn-${opt.id}`}
                type="button"
                role="radio"
                aria-checked={profile === opt.id}
                className={`segmented-btn ${profile === opt.id ? 'segmented-btn--active' : ''}`}
                onClick={() => setProfile(opt.id)}
                disabled={isUploading}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="toggle-list">
          <label className="studio-toggle" htmlFor="toggle-deep-synth">
            <input
              id="toggle-deep-synth"
              type="checkbox"
              checked={deepSynthDecomposition}
              onChange={(e) => setDeepSynthDecomposition(e.target.checked)}
              disabled={isUploading}
            />
            <span className="studio-toggle__track" aria-hidden="true" />
            <span className="studio-toggle__text">
              <strong>Decomposição profunda de synths e leads</strong>
              <span>
                Busca automática de leads melódicos, pads, arpejos e efeitos descartando camadas &lt; -48 dBFS.
              </span>
            </span>
          </label>

          <label className="studio-toggle" htmlFor="toggle-dereverb-vocals">
            <input
              id="toggle-dereverb-vocals"
              type="checkbox"
              checked={dereverbVocals}
              onChange={(e) => setDereverbVocals(e.target.checked)}
              disabled={isUploading}
            />
            <span className="studio-toggle__track" aria-hidden="true" />
            <span className="studio-toggle__text">
              <strong>Redução de reverberação nos vocais</strong>
              <span>Atenua cauda difusa na sub-separação de voz principal e harmonias.</span>
            </span>
          </label>
        </div>
      </div>

      <div
        id="audio-upload-dropzone"
        role="button"
        tabIndex={0}
        aria-label="Área para arrastar e soltar arquivos WAV, MP3 ou FLAC"
        className={`dropzone ${isDragging ? 'dropzone--active' : ''} ${isUploading ? 'dropzone--busy' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => !isUploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !isUploading) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          id="audio-file-input"
          type="file"
          accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac"
          style={{ display: 'none' }}
          onChange={handleInputChange}
          disabled={isUploading}
        />

        <div className="dropzone__icon-ring" aria-hidden="true">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
        </div>

        <p className="dropzone__heading">
          {isUploading
            ? 'Enviando áudio para o motor...'
            : isDragging
              ? 'Solte o arquivo de áudio aqui'
              : 'Arraste e solte sua música aqui'}
        </p>

        <p className="dropzone__hint">
          Ou clique para selecionar um arquivo do computador. Limite de até 500 MB por sessão.
        </p>

        <div className="format-specs-row" aria-label="Formatos suportados">
          {['WAV', 'MP3', 'FLAC'].map((fmt) => {
            const enabled = supportedFormats.length === 0 || supportedFormats.includes(fmt);
            return (
              <span
                key={fmt}
                className="format-pill"
                style={{ opacity: enabled ? 1 : 0.45 }}
                title={enabled ? `${fmt} pronto` : `${fmt} requer FFmpeg instalado`}
              >
                {fmt}
              </span>
            );
          })}
        </div>

        <button
          id="select-audio-file-btn"
          type="button"
          className="btn-primary"
          disabled={isUploading}
          onClick={(e) => {
            e.stopPropagation();
            inputRef.current?.click();
          }}
        >
          {isUploading ? 'Enviando...' : 'Selecionar Arquivo de Áudio'}
        </button>
      </div>

      {displayedError && (
        <div className="inline-error" id="upload-error-message" role="alert">
          {displayedError}
        </div>
      )}

      <div className="invariant-strip" aria-label="Invariantes internos de áudio">
        <span>
          <strong>Master &amp; Stems:</strong> 44100 Hz · 24-bit PCM · Stereo
        </span>
        <span>
          <strong>Sincronização:</strong> 12+ camadas com samples exatos
        </span>
      </div>
    </section>
  );
}
