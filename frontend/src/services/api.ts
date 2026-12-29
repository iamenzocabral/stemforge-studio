/** REST & real-time WebSocket client for StemForge Studio Engine */

import type {
  AsyncJobResponse,
  ExtractLayerRequest,
  Project,
  ProjectSummary,
  SeparationProfile,
  StudioSocketEvent,
  SystemHealth,
  UndoExtractionResponse,
  UploadResponse,
} from '../types/studio';

const API_BASE = '/api/v1';

export interface UploadOptions {
  autoSeparate?: boolean;
  profile?: SeparationProfile;
  dereverbVocals?: boolean;
  deepSynthDecomposition?: boolean;
}

async function parseErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === 'string') {
      return body.detail;
    }
  } catch {
    // ignore parse failure
  }
  return fallback;
}

export async function fetchSystemHealth(): Promise<SystemHealth> {
  const res = await fetch(`${API_BASE}/system/health`);
  if (!res.ok) {
    throw new Error(`Falha ao consultar diagnóstico do motor (${res.status}).`);
  }
  return res.json();
}

export async function fetchRecentProjects(): Promise<ProjectSummary[]> {
  const res = await fetch(`${API_BASE}/projects`);
  if (!res.ok) {
    throw new Error(`Falha ao carregar projetos recentes (${res.status}).`);
  }
  return res.json();
}

export async function fetchProject(projectId: string): Promise<Project> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}`);
  if (!res.ok) {
    throw new Error(`Projeto não encontrado (${res.status}).`);
  }
  return res.json();
}

export async function uploadAudioFile(
  file: File,
  options: UploadOptions = {},
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('auto_separate', String(options.autoSeparate ?? true));
  formData.append('separation_profile', options.profile ?? 'balanced');
  formData.append('dereverb_vocals', String(options.dereverbVocals ?? false));
  formData.append('deep_synth_decomposition', String(options.deepSynthDecomposition ?? false));

  const res = await fetch(`${API_BASE}/projects/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Erro ao enviar arquivo (${res.status}).`));
  }
  return res.json();
}

export async function extractLayerOnDemand(
  projectId: string,
  payload: ExtractLayerRequest,
): Promise<AsyncJobResponse> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}/extract`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao extrair camada (${res.status}).`));
  }
  return res.json();
}

export async function undoExtraction(
  projectId: string,
  extractionId?: string,
): Promise<UndoExtractionResponse> {
  const url = extractionId
    ? `${API_BASE}/projects/${encodeURIComponent(projectId)}/extractions/${encodeURIComponent(extractionId)}/undo`
    : `${API_BASE}/projects/${encodeURIComponent(projectId)}/extractions/undo`;

  const res = await fetch(url, { method: 'POST' });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Não foi possível desfazer a extração (${res.status}).`));
  }
  return res.json();
}

export async function updateBeatGrid(
  projectId: string,
  payload: import('../types/studio').BeatGridUpdateRequest,
): Promise<Project> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}/analysis/beatgrid`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao atualizar grade musical (${res.status}).`));
  }
  return res.json();
}

export async function fetchTrackPeaks(
  projectId: string,
  trackId: string,
): Promise<import('../types/studio').WaveformPeaksPyramid> {
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(projectId)}/peaks/${encodeURIComponent(trackId)}`,
  );
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao carregar picos da faixa (${res.status}).`));
  }
  return res.json();
}

export async function saveDawSession(
  projectId: string,
  payload: {
    tracks?: Project['tracks'];
    master_mixer?: Project['master_mixer'];
    beat_grid?: Project['beat_grid'];
  },
): Promise<Project> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}/session`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao salvar sessão DAW (${res.status}).`));
  }
  return res.json();
}

export async function transformProjectAudio(
  projectId: string,
  payload: import('../types/studio').TransformAudioRequest,
): Promise<import('../types/studio').TransformAudioResponse> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}/transform`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao processar áudio offline (${res.status}).`));
  }
  return res.json();
}

export async function startProjectExport(
  projectId: string,
  payload: import('../types/studio').ExportRequest,
): Promise<import('../types/studio').ExportStartResponse> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao iniciar exportação (${res.status}).`));
  }
  return res.json();
}

export async function fetchExportStatus(
  projectId: string,
  exportId: string,
): Promise<import('../types/studio').ExportResult> {
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(projectId)}/exports/${encodeURIComponent(exportId)}`,
  );
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, `Falha ao consultar exportação (${res.status}).`));
  }
  return res.json();
}

export async function deleteProjectById(projectId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(projectId)}`, {
    method: 'DELETE',
  });
  if (!res.ok && res.status !== 204) {
    throw new Error(`Não foi possível remover o projeto (${res.status}).`);
  }
}

export function getAudioStreamUrl(projectId: string, trackId?: string): string {
  const base = `${API_BASE}/projects/${encodeURIComponent(projectId)}/audio/stream`;
  if (trackId) {
    return `${base}?track_id=${encodeURIComponent(trackId)}`;
  }
  return base;
}

export interface StudioSocketHandlers {
  onEvent: (event: StudioSocketEvent) => void;
  onStatusChange: (connected: boolean) => void;
}

export function connectStudioWebSocket(handlers: StudioSocketHandlers): () => void {
  let active = true;
  let socket: WebSocket | null = null;
  let reconnectTimer: number | null = null;
  let pingTimer: number | null = null;

  const buildUrl = () => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${protocol}//${window.location.host}${API_BASE}/ws/events`;
  };

  const cleanupTimers = () => {
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
  };

  const connect = () => {
    if (!active) return;
    cleanupTimers();

    try {
      socket = new WebSocket(buildUrl());
    } catch {
      handlers.onStatusChange(false);
      reconnectTimer = window.setTimeout(connect, 2500);
      return;
    }

    socket.onopen = () => {
      if (!active) return;
      handlers.onStatusChange(true);
      pingTimer = window.setInterval(() => {
        if (socket && socket.readyState === WebSocket.OPEN) {
          socket.send('ping');
        }
      }, 20000);
    };

    socket.onmessage = (msg) => {
      if (!active) return;
      try {
        const parsed = JSON.parse(msg.data) as StudioSocketEvent;
        handlers.onEvent(parsed);
      } catch {
        // Ignore non-JSON frames
      }
    };

    socket.onclose = () => {
      if (!active) return;
      handlers.onStatusChange(false);
      cleanupTimers();
      reconnectTimer = window.setTimeout(connect, 2500);
    };

    socket.onerror = () => {
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.close();
      }
    };
  };

  connect();

  return () => {
    active = false;
    cleanupTimers();
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onclose = null;
      socket.onerror = null;
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
        socket.close();
      }
      socket = null;
    }
  };
}
