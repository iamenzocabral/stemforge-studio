import type { SystemWarning } from '../types/studio';

interface SystemAlertsProps {
  warnings: SystemWarning[];
}

export function SystemAlerts({ warnings }: SystemAlertsProps) {
  if (warnings.length === 0) {
    return null;
  }

  return (
    <section className="alerts-stack" id="system-alerts-region" aria-label="Avisos do sistema de áudio">
      {warnings.map((warning) => (
        <div
          key={`${warning.code}-${warning.title}`}
          className={`system-alert system-alert--${warning.severity}`}
          role="status"
        >
          <div className="system-alert__icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
              <line x1="12" y1="9" x2="12" y2="13" />
              <line x1="12" y1="17" x2="12.01" y2="17" />
            </svg>
          </div>
          <div className="system-alert__body">
            <span className="system-alert__title">{warning.title}</span>
            <p className="system-alert__message">{warning.message}</p>
            {warning.suggestion && (
              <p className="system-alert__suggestion">{warning.suggestion}</p>
            )}
          </div>
        </div>
      ))}
    </section>
  );
}
