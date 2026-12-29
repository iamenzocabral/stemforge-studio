# ARCHITECTURE.md — Arquitetura do StemForge Studio

Este documento registra as decisões arquiteturais permanentes (ADRs), a stack tecnológica escolhida, o pipeline de processamento de áudio, o modelo de dados completo e os protocolos de comunicação em tempo real do **StemForge Studio**.

---

## 1. Visão Geral da Arquitetura

O **StemForge Studio** adota uma arquitetura local cliente-servidor desacoplada em dois processos complementares:

1. **Studio Engine (Backend — Python / FastAPI):** responsável por ingestão de arquivos, decodificação e padronização DSP, persistência do modelo de projeto, fila assíncrona em segundo plano, streaming parcial HTTP Range, comunicação WebSocket em tempo real e orquestração de modelos de IA (GPU/CPU/Mock).
2. **Studio Interface (Frontend — React / TypeScript / Web Audio API):** responsável pela experiência visual estilo DAW em tema escuro, upload por drag-and-drop, visualização de progresso em tempo real, renderização de formas de onda, controles de mixer e reprodução multi-faixa sincronizada de baixa latência.

```mermaid
flowchart TD
    subgraph Frontend["Studio Interface (React 19 + TypeScript + Vite + Web Audio API)"]
        UI["Tela Inicial / DAW Timeline / Mixer"]
        WSClient["Cliente WebSocket (Progresso e Diagnósticos)"]
        Player["Engine de Reprodução (HTTP 206 Range + Web Audio)"]
    end

    subgraph Backend["Studio Engine (Python 3.12 + FastAPI + Uvicorn)"]
        REST["REST API (/api/v1/projects, /system/health)"]
        Stream["Streaming Parcial (/audio/stream - 206 Partial Content)"]
        WSHub["WebSocket Hub (/api/v1/ws/events, /ws/projects/{id})"]
        Queue["Fila Assíncrona em Background (asyncio + ThreadPool)"]
        DSP["Audio Processor (44100 Hz / 24-bit / Stereo + Validador)"]
        AI["AI Engine (Auto CUDA/MPS/CPU + STEMFORGE_MOCK_AI)"]
        Diag["System Diagnostics (FFmpeg / FFprobe / Hardware)"]
    end

    subgraph Storage["Persistência Local"]
        SQLite["SQLite (aiosqlite)"]
        Disk["Disco (data/projects/{id}/{source,master,stems,peaks} + project.json)"]
    end

    UI --> REST
    WSClient <--> WSHub
    Player --> Stream
    REST --> Queue
    REST --> SQLite
    REST --> Diag
    Queue --> DSP
    Queue --> AI
    Queue --> WSHub
    DSP --> Disk
    AI --> Disk
    Queue --> SQLite
    Stream --> Disk
```

---

## 2. Decisões Arquiteturais e Justificativa da Stack (ADRs)

### ADR-001: Python 3.12 + FastAPI + Pydantic v2 no Motor de Áudio e IA
- **Decisão:** Utilizar Python 3.12 com FastAPI, Uvicorn e Pydantic v2 para todo o backend de processamento.
- **Justificativa:**
  - **Máxima compatibilidade com IA moderna de áudio:** praticamente todos os modelos estado-da-arte de separação musical — **HTDemucs / Demucs v4**, **BS-RoFormer**, **Mel-Band RoFormer**, **MDX-Net**, **audio-separator**, além de **PyTorch**, **torchaudio**, **ONNX Runtime**, **librosa** e **madmom/essentia** — têm suporte primário e nativo em Python.
  - **Sem ponte FFI frágil:** rodar a orquestração diretamente em Python elimina camadas complexas de IPC entre C++/Rust e PyTorch, mantendo o código enxuto e fácil de atualizar conforme novos modelos surgem.
  - **I/O assíncrono de alta performance:** FastAPI oferece WebSockets nativos, `StreamingResponse` para HTTP `206 Partial Content`, validação rigorosa com Pydantic v2 e documentação OpenAPI automática.

### ADR-002: React 19 + TypeScript + Vite + Vanilla CSS + Web Audio API na Interface
- **Decisão:** Utilizar React 19 com TypeScript, Vite, CSS nativo modular (design system próprio) e Web Audio API para a interface de estúdio.
- **Justificativa:**
  - **Interface fluida de áudio em tempo real:** a **Web Audio API** (evoluindo para `AudioWorklet` e nós de ganho/pan/EQ nativos do navegador) oferece clock de áudio dedicado em thread de alta prioridade, garantindo reprodução multi-faixa sincronizada sem jitter de UI.
  - **Escalabilidade para DAW:** combina perfeitamente com renderização Canvas 2D / WebGL de formas de onda e timeline a 60 fps, mantendo o estado declarativo em TypeScript espelhado ao backend.
  - **Portabilidade desktop futura:** a mesma interface web pode ser empacotada nativamente em **Tauri** ou **Electron** futuramente sem reescrita.
  - **Controle visual total:** Vanilla CSS com tokens de design permite estética pro-audio de precisão sem overhead ou abstrações rígidas.

### ADR-003: FFmpeg/FFprobe + `soundfile`/`scipy`/`numpy` para DSP Determinístico
- **Decisão:** Usar `ffmpeg`/`ffprobe` como decodificador universal (MP3, FLAC, WAV, etc.) e padronizador primário para `pcm_s24le`, complementado por `soundfile`, `scipy` e `numpy` para validação bit-a-bit de invariantes, geração de picos de forma de onda e fallback nativo para WAV quando `ffmpeg` não estiver instalado.
- **Justificativa:** Garante cobertura total dos formatos de entrada do usuário, degradação elegante com avisos claros se faltar o binário externo e verificação matemática exata de taxa de amostragem (`44100 Hz`), profundidade (`24 bits`), canais (`2`) e contagem exata de samples (`num_samples`).

### ADR-004: SQLite (`aiosqlite`) + Manifesto `project.json` por Projeto
- **Decisão:** Persistir o catálogo de projetos e o estado completo das sessões em SQLite local assíncrono (`data/stemforge.db`) e espelhar cada projeto em `<project_dir>/project.json`.
- **Justificativa:** Zero configuração de banco externo para o usuário final, transações ACID rápidas para atualizações de fila/mixer e portabilidade total de cada pasta de projeto.

---

## 3. Regras Técnicas Obrigatórias do Pipeline de Áudio e IA

### 3.1 Padronização Interna e Invariante de Alinhamento de Fase
Todo arquivo recebido (WAV, MP3 ou FLAC) passa pela etapa de padronização antes de qualquer análise ou separação:

- **Formato alvo obrigatório:** WAV PCM 24-bit Little-Endian (`PCM_24` / `pcm_s24le`).
- **Taxa de amostragem obrigatória:** `44100 Hz`.
- **Canais obrigatórios:** `2` (Estéreo). Se a entrada for mono, o canal é duplicado de forma idêntica para L/R; se for multicanal (>2), é realizado downmix estéreo determinístico.
- **Invariante de Sincronização (`num_samples`):**
  - Após a geração do `master_44100_24bit.wav`, sua contagem exata de frames (`master_num_samples`) torna-se a referência imutável do projeto.
  - **Todo stem e sub-stem gerado** passa por um passo obrigatório de alinhamento (`align_sample_length`) e verificação (`validate_audio_invariant`), garantindo:
    - `sample_rate == 44100`
    - `bit_depth == 24`
    - `channels == 2`
    - `num_samples == master_num_samples`
  - Isso elimina deslocamento de janela STFT, drift de reamostragem e cancelamentos de fase ao somar ou alternar stems na timeline.

### 3.2 Detecção Automática de Hardware e Modo Simulado (`STEMFORGE_MOCK_AI`)
O módulo `backend/app/ai/device.py` resolve o dispositivo de execução dinamicamente:
1. Se `STEMFORGE_MOCK_AI` estiver ativo (`1`/`true`/`yes`), seleciona o modo `mock` (execução rápida em memória/CPU sem download de modelos).
2. Caso contrário, tenta detectar PyTorch:
   - `cuda` (se `torch.cuda.is_available()`), reportando nome da GPU e VRAM.
   - `mps` (se `torch.backends.mps.is_available()`), para Apple Silicon.
   - `cpu` como fallback garantido.
3. A abstração `BaseSeparator` define o contrato único para adaptadores reais futuros (HTDemucs, BS-RoFormer, Mel-Band RoFormer) e para o `MockSeparator` (que divide o sinal estéreo em camadas espectrais complementares mantendo exatamente `44100 Hz`, `24 bits`, `2 canais` e `master_num_samples` — inclusive com soma coerente em fase).

---

## 4. Organização Determinística em Disco

```text
<STEMFORGE_DATA_DIR>/
├── stemforge.db                              # Banco SQLite (projetos, jobs e estado completo)
└── projects/
    └── <project_id>/
        ├── project.json                      # Manifesto JSON completo e portável do projeto
        ├── source/
        │   └── <original_filename>           # Arquivo original preservado sem alteração
        ├── master/
        │   └── master_44100_24bit.wav        # Master padronizado (44100 Hz, 24-bit, Stereo)
        ├── stems/
        │   ├── vocals.wav                    # Stems e sub-stems (44100 Hz, 24-bit, Stereo, mesmo num_samples)
        │   ├── drums.wav
        │   ├── bass.wav
        │   └── other.wav
        └── peaks/
            └── master_peaks.json             # Envelope de picos normalizados para renderização rápida da waveform
```

---

## 5. Modelo de Dados Completo

O domínio é definido como fonte única da verdade em `backend/app/models/domain.py` e espelhado em `frontend/src/types/studio.ts`:

```mermaid
erDiagram
    PROJECT ||--o{ TRACK : "possui"
    TRACK ||--o{ TRACK : "sub-faixas (parent_track_id)"
    TRACK ||--o{ TIMELINE_CLIP : "contem"
    TRACK ||--|| MIXER_CHANNEL_STATE : "configura"
    PROJECT ||--|| BEAT_GRID : "define"
    BEAT_GRID ||--o{ BEAT_MARKER : "lista"
    PROJECT ||--|| MIXER_CHANNEL_STATE : "master_mixer"
    PROJECT ||--o{ PROCESSING_JOB : "executa"
```

### Entidades Principais
- **`Project`**:
  - Identificação: `id`, `name`, `status` (`queued`, `processing`, `ready`, `error`), `created_at`, `updated_at`.
  - Áudio: `original_filename`, `original_format`, `source_audio_path`, `master_audio_path`, `sample_rate` (`44100`), `bit_depth` (`24`), `channels` (`2`), `num_samples`, `duration_seconds`, `file_size_bytes`, `waveform_peaks`.
  - Musicalidade: `beat_grid` (inclui `bpm`, `bpm_confidence`, `time_signature_numerator`, `time_signature_denominator`, `musical_key`, `musical_scale`, `key_confidence`, `beats[]`).
  - Sessão DAW: `tracks[]`, `master_mixer`, `warnings[]`, `error_message`.
- **`Track`** (Faixas e Sub-faixas):
  - `id`, `project_id`, `parent_track_id` (`null` para faixa raiz, ID da faixa pai para sub-faixa), `name`, `role` (`master`, `vocals`, `lead_vocals`, `backing_vocals`, `drums`, `kick`, `snare`, `hihat`, `percussion`, `bass`, `other`, `guitar`, `piano`, `synth`, `custom`), `color`, `order_index`, `is_subtrack`, `audio_path`, `sample_rate`, `bit_depth`, `channels`, `num_samples`, `waveform_peaks`, `mixer` (`MixerChannelState`), `clips[]`.
- **`TimelineClip`**:
  - `id`, `track_id`, `name`, `source_audio_path`, `start_sample`, `start_beat`, `duration_samples`, `offset_samples`, `gain_db`, `fade_in_samples`, `fade_out_samples`, `time_stretch_ratio`, `pitch_semitones`, `muted`, `color`.
- **`BeatGrid` & `BeatMarker`**:
  - `bpm`, `bpm_confidence`, `time_signature_numerator`, `time_signature_denominator`, `musical_key`, `musical_scale`, `key_confidence`.
  - Cada `BeatMarker`: `index`, `time_seconds`, `sample_position`, `bar_number`, `beat_in_bar`, `is_downbeat`.
- **`MixerChannelState`**:
  - `volume_db` (padrão `0.0`), `pan` (`-1.0` a `1.0`), `mute`, `solo`, `eq_low_db`, `eq_mid_db`, `eq_high_db`, `high_pass_hz`, `low_pass_hz`, `send_reverb`, `send_delay`, `phase_invert`.

---

## 6. Contratos de API, Streaming e Tempo Real

### 6.1 Endpoints REST (`/api/v1`)
- `GET /api/v1/system/health`: retorna estado do servidor, disponibilidade de `ffmpeg`/`ffprobe`, acelerador detectado (`cuda`/`mps`/`cpu`), flag `mock_ai_mode` e lista de `warnings[]` amigáveis.
- `POST /api/v1/projects/upload`: recebe `multipart/form-data` (WAV, MP3, FLAC), valida extensão, persiste o arquivo em `source/`, registra o projeto, enfileira o job assíncrono e retorna `202 Accepted` com `{ project, job_id }`.
- `GET /api/v1/projects`: lista projetos recentes ordenados por `updated_at DESC`.
- `GET /api/v1/projects/{project_id}`: retorna o estado completo do projeto (incluindo faixas, sub-faixas, clips, beat grid e mixer).
- `DELETE /api/v1/projects/{project_id}`: remove o projeto do SQLite e limpa sua pasta em disco.
- `GET /api/v1/projects/{project_id}/audio/stream`: serve `master_44100_24bit.wav` (ou stem via query `?track_id=...`) com suporte completo a `Accept-Ranges: bytes` e **`HTTP 206 Partial Content`** em chunks de 64 KB para reprodução e busca instantâneas.

### 6.2 Protocolo WebSocket em Tempo Real
- `WS /api/v1/ws/events`: canal global para a tela inicial de estúdio (recebe `system_status` imediatamente ao conectar e todos os eventos de jobs em andamento).
- `WS /api/v1/ws/projects/{project_id}`: canal dedicado a um projeto específico.
- Formato de evento JSON:
  ```json
  {
    "type": "job_progress",
    "project_id": "proj_abc123",
    "job_id": "job_xyz789",
    "stage": "standardizing",
    "stage_label": "Padronizando áudio para 44.1 kHz / 24-bit Estéreo",
    "progress": 55,
    "status": "processing",
    "message": "Convertendo taxa de amostragem e validando alinhamento...",
    "warnings": [],
    "timestamp": "2026-12-29T19:15:00Z"
  }
  ```

---

## 7. Roteiro de Evolução

- **Fase 1 (Atual):** Governança, arquitetura, ingestão WAV/MP3/FLAC, padronização `44100 Hz / 24-bit / Stereo`, modelo completo de dados, fila assíncrona, streaming `206 Partial Content`, WebSocket em tempo real, modo `STEMFORGE_MOCK_AI` e tela inicial dark studio.
- **Fase 2:** Integração completa com modelos neurais (HTDemucs / BS-RoFormer) para separação em 4/6+ camadas e sub-camadas hierárquicas.
- **Fase 3:** Timeline DAW interativa com Canvas/WebGL, edição de clips (recorte, fade, loop, snap à grade de batidas), reprodução multi-faixa sincronizada via Web Audio API (`AudioWorklet`) e console de mixer completo.
- **Fase 4:** Exportação de remix master e bounce individual de stems com preservação bit-exact de `44100 Hz / 24-bit`.
