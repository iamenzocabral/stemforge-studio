/** REST & real-time WebSocket client for StemForge Studio Engine */

import type {
  Project,
  ProjectSummary,
  StudioSocketEvent,
  SystemHealth,
  UploadResponse,
} from '../types/studio';

const API_BASE = '/api/v1';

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

export async function uploadAudioFile(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/projects/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    let detail = `Erro ao enviar arquivo (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body?.detail === 'string') {
        detail = body.detail;
      }
    } catch {
      // keep default detail
    }
    throw new Error(detail);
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
