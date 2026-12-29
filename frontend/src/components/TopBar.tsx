import type { SystemHealth } from '../types/studio';

interface TopBarProps {
  health: SystemHealth | null;
  wsConnected: boolean;
}

export function TopBar({ health, wsConnected }: TopBarProps) {
  const ffmpegOk = health ? health.ffmpeg_available : null;

  return (
    <header className="studio-topbar" aria-label="Barra de status do estúdio">
      <div className="brand-lockup">
        <div className="brand-mark" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
            <rect x="2" y="9" width="3" height="6" rx="1.2" fill="currentColor" />
            <rect x="7" y="5" width="3" height="14" rx="1.2" fill="currentColor" />
            <rect x="12" y="2" width="3" height="20" rx="1.2" fill="currentColor" />
            <rect x="17" y="7" width="3" height="10" rx="1.2" fill="currentColor" />
          </svg>
        </div>
        <div className="brand-text">
          <span className="brand-name">StemForge Studio</span>
          <span className="brand-subtitle">Audio Engine · 44.1 kHz / 24-bit</span>
        </div>
      </div>

      <div className="engine-readout-strip">
        <div className="readout-chip" id="readout-clock" title="Padrão interno de amostragem e fase">
          <span className="led led--green" aria-hidden="true" />
          <span>44.1 kHz · 24-BIT · STEREO</span>
        </div>

        <div className="readout-chip" id="readout-compute" title="Dispositivo de processamento de IA">
          <span
            className={`led ${health?.compute_device === 'cuda' || health?.compute_device === 'mps' ? 'led--green' : 'led--amber'}`}
            aria-hidden="true"
          />
          <span>{health ? health.compute_device_label : 'Detectando hardware...'}</span>
        </div>

        <div className="readout-chip" id="readout-ffmpeg" title="Disponibilidade do decodificador FFmpeg">
          <span
            className={`led ${ffmpegOk === null ? 'led--muted' : ffmpegOk ? 'led--green' : 'led--amber'}`}
            aria-hidden="true"
          />
          <span>{ffmpegOk === null ? 'FFmpeg ...' : ffmpegOk ? 'FFmpeg OK' : 'FFmpeg Ausente'}</span>
        </div>

        <div className="readout-chip" id="readout-ws" title="Canal de progresso em tempo real">
          <span className={`led ${wsConnected ? 'led--green' : 'led--red'}`} aria-hidden="true" />
          <span>{wsConnected ? 'Tempo Real Conectado' : 'Reconectando WS...'}</span>
        </div>
      </div>
    </header>
  );
}
