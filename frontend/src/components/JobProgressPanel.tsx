import type { JobProgressEvent, JobStage } from '../types/studio';

interface JobProgressPanelProps {
  event: JobProgressEvent | null;
}

const PIPELINE_STEPS: Array<{ key: string; label: string }> = [
  { key: 'standardize', label: '44.1k / 24b' },
  { key: 'stage1', label: 'Estágio 1 (6x)' },
  { key: 'stage2', label: 'Estágio 2 (Sub)' },
  { key: 'stage3', label: 'Estágio 3 (IA)' },
  { key: 'done', label: 'Pronto' },
];

const STAGE_ORDER: Record<JobStage, number> = {
  queued: 0,
  validating: 0,
  standardizing: 0,
  analyzing: 0,
  stage1_macro: 1,
  stage2_sub: 2,
  stage3_text: 3,
  extracting: 3,
  separating: 2,
  rendering: 4,
  finalizing: 4,
  completed: 5,
  failed: -1,
};

export function JobProgressPanel({ event }: JobProgressPanelProps) {
  if (!event) {
    return (
      <section className="rack-panel" id="job-progress-panel" aria-label="Monitor de processamento em tempo real">
        <div className="rack-header">
          <h2 className="section-title">Monitor de Processamento</h2>
          <span className="mono-tag">AGUARDANDO ENTRADA</span>
        </div>
        <p className="progress-message">
          Assim que um arquivo for enviado ou uma camada for extraída sob demanda, este painel
          exibirá o estágio ativo do pipeline, porcentagem e validação de alinhamento de fase via WebSocket.
        </p>
      </section>
    );
  }

  const isDone = event.stage === 'completed';
  const isFailed = event.stage === 'failed';
  const currentRank = STAGE_ORDER[event.stage] ?? 0;

  return (
    <section className="rack-panel progress-panel" id="job-progress-panel" aria-live="polite">
      <div className="rack-header" style={{ marginBottom: 0 }}>
        <h2 className="section-title">Monitor de Processamento</h2>
        <span className="mono-tag">{event.job_id}</span>
      </div>

      <div className="progress-meta">
        <span className="progress-stage-label" id="job-stage-label">
          {event.stage_label}
        </span>
        <span
          id="job-progress-percent"
          className={`progress-percent ${isDone ? 'progress-percent--done' : isFailed ? 'progress-percent--error' : ''}`}
        >
          {event.progress}%
        </span>
      </div>

      <div
        className="meter-track"
        role="progressbar"
        aria-valuenow={event.progress}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div
          className={`meter-fill ${isDone ? 'meter-fill--done' : isFailed ? 'meter-fill--error' : ''}`}
          style={{ width: `${event.progress}%` }}
        />
      </div>

      <p className="progress-message" id="job-stage-message">
        {event.message}
      </p>

      <div className="stage-steps" aria-label="Etapas do pipeline em 3 estágios">
        {PIPELINE_STEPS.map((step, index) => {
          let cls = 'stage-step';
          if (isFailed) {
            cls += index === 0 ? ' stage-step--failed' : '';
          } else if (isDone || index < currentRank) {
            cls += ' stage-step--done';
          } else if (index === currentRank) {
            cls += ' stage-step--active';
          }
          return (
            <div key={step.key} className={cls}>
              {step.label}
            </div>
          );
        })}
      </div>
    </section>
  );
}
