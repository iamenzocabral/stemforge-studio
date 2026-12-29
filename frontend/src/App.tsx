import { useCallback, useEffect, useState } from 'react';
import { JobProgressPanel } from './components/JobProgressPanel';
import { RecentProjects } from './components/RecentProjects';
import { SystemAlerts } from './components/SystemAlerts';
import { TopBar } from './components/TopBar';
import { UploadDropzone } from './components/UploadDropzone';
import {
  connectStudioWebSocket,
  deleteProjectById,
  fetchRecentProjects,
  fetchSystemHealth,
  uploadAudioFile,
} from './services/api';
import type {
  JobProgressEvent,
  ProjectSummary,
  StudioSocketEvent,
  SystemHealth,
  SystemWarning,
} from './types/studio';

function mergeWarnings(a: SystemWarning[], b: SystemWarning[]): SystemWarning[] {
  const seen = new Set<string>();
  const out: SystemWarning[] = [];
  for (const item of [...a, ...b]) {
    if (!seen.has(item.code)) {
      seen.add(item.code);
      out.push(item);
    }
  }
  return out;
}

export function App() {
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [loadingProjects, setLoadingProjects] = useState(true);
  const [wsConnected, setWsConnected] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [latestJobEvent, setLatestJobEvent] = useState<JobProgressEvent | null>(null);

  const refreshProjects = useCallback(async () => {
    try {
      const list = await fetchRecentProjects();
      setProjects(list);
    } catch {
      // Handled silently if backend is momentarily unavailable
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  useEffect(() => {
    void fetchSystemHealth()
      .then((h) => setHealth(h))
      .catch(() => {});
    void refreshProjects();

    const disconnect = connectStudioWebSocket({
      onStatusChange: (connected) => setWsConnected(connected),
      onEvent: (event: StudioSocketEvent) => {
        if (event.type === 'system_status') {
          setHealth(event.health);
          return;
        }
        if (event.type === 'job_progress') {
          setLatestJobEvent(event);
          if (event.project) {
            const incoming = event.project;
            setProjects((prev) => {
              const exists = prev.some((p) => p.id === incoming.id);
              if (exists) {
                return prev.map((p) => (p.id === incoming.id ? incoming : p));
              }
              return [incoming, ...prev];
            });
          } else if (event.stage === 'completed' || event.stage === 'failed') {
            void refreshProjects();
          }
        }
      },
    });

    return disconnect;
  }, [refreshProjects]);

  const handleFileSelected = async (file: File) => {
    setUploadError(null);
    setIsUploading(true);
    try {
      await uploadAudioFile(file);
      await refreshProjects();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Falha inesperada ao enviar o arquivo.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteProject = async (projectId: string) => {
    try {
      await deleteProjectById(projectId);
      setProjects((prev) => prev.filter((p) => p.id !== projectId));
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Não foi possível excluir o projeto.');
    }
  };

  const activeWarnings = mergeWarnings(
    health?.warnings ?? [],
    latestJobEvent?.warnings ?? [],
  );

  return (
    <div className="studio-shell">
      <TopBar health={health} wsConnected={wsConnected} />

      <main className="studio-main">
        <SystemAlerts warnings={activeWarnings} />

        <div className="studio-workbench">
          <div className="workbench-column">
            <UploadDropzone
              isUploading={isUploading}
              supportedFormats={health?.supported_formats ?? ['WAV', 'MP3', 'FLAC']}
              onFileSelected={(file) => void handleFileSelected(file)}
              errorMessage={uploadError}
            />
            <JobProgressPanel event={latestJobEvent} />
          </div>

          <div className="workbench-column">
            <RecentProjects
              projects={projects}
              loading={loadingProjects}
              onDeleteProject={(id) => void handleDeleteProject(id)}
            />
          </div>
        </div>
      </main>

      <footer className="studio-footer">
        <span>StemForge Studio · Fase 1 (Ingestão, Padronização DSP e Streaming Parcial)</span>
        <span>Invariante Ativo: 44100 Hz · 24-bit PCM · Stereo · Alinhamento Exato de Fase</span>
      </footer>
    </div>
  );
}

export default App;
