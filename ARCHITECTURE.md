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

### 3.2 Detecção Automática de Hardware, Liberação de Memória e Modo Simulado (`STEMFORGE_MOCK_AI`)
O módulo `backend/app/ai/device.py` resolve o dispositivo de execução dinamicamente:
1. Se `STEMFORGE_MOCK_AI` estiver ativo (`1`/`true`/`yes`), seleciona o modo simulado determinístico (execução rápida em memória/CPU sem download de modelos pesados).
2. Caso contrário, tenta detectar PyTorch:
   - `cuda` (se `torch.cuda.is_available()`), reportando nome da GPU e VRAM.
   - `mps` (se `torch.backends.mps.is_available()`), para Apple Silicon.
   - `cpu` como fallback garantido.
3. Entre cada estágio do pipeline (`Estágio 1 → Estágio 2 → Estágio 3`), `release_compute_memory()` libera explicitamente tensores/modelos intermediários, executa `gc.collect()` e chama `torch.cuda.empty_cache()` / `torch.mps.empty_cache()` quando disponíveis.

### 3.3 Pipeline de Separação em Três Estágios (12+ Camadas Especializadas)
1. **Estágio 1 — Separação Macro (6 stems):** decompõe o master em `vocals`, `drums`, `bass`, `guitar`, `piano` e `other` com conservação de energia (`other = master - soma(demais)`) e perfis selecionáveis: `fast` (Rápido), `balanced` (Equilibrado) e `maximum` (Máximo).
2. **Estágio 2 — Sub-Separação Automática (10 sub-camadas especializadas):**
   - **Vocais:** divide `vocals` em `lead_vocals` e `backing_vocals`, com opção `dereverb_vocals` para atenuação de reverberação.
   - **Bateria:** divide `drums` em `kick`, `snare`, `hihat`, `toms`, `cymbals_percussion` e `drums_residual` (subtração exata preservando todos os transientes).
   - **Baixo (Fase Linear em $90\text{ Hz}$):** divide `bass` em `sub_bass` (`< 90 Hz`) e `mid_bass` (`>= 90 Hz`) via filtro FIR simétrico passa-baixas de fase linear + complemento exato $h_{\text{HP}}[n] = \delta[n - M] - h_{\text{LP}}[n]$, garantindo erro de reconstrução inferior a $-60\text{ dB}$ (tipicamente $<-130\text{ dB}$ em 24-bit).
3. **Estágio 3 — Extração Guiada por Texto e Subtração Exata do Residual:**
   - Extrai qualquer camada descrita por texto (`leads`, `synths`, `pads`, `arpejos`, `cordas`, `metais`, `efeitos`, ou prompt livre) da faixa `other` ou de qualquer faixa residual, na música inteira ou em um trecho específico (`[start_sample, end_sample)`).
   - Atualiza a faixa de origem pela subtração ponto a ponto ($\text{residual}[n] = \text{origem}[n] - \text{extraído}[n]$), evitando duplicação sonora e mantendo reconstrução matemática exata mesmo após extrações consecutivas.
   - Com `deep_synth_decomposition=true` no envio, dispara automaticamente buscas por leads melódicos, pads, arpejos e efeitos, descartando camadas silenciosas abaixo de $-48\text{ dBFS}$.
   - Toda extração sob demanda grava backup atômico em `backups/<extraction_id>/source_backup.wav` para permitir **Desfazer** com restauração exata.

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
        │   ├── stage1/                       # 6 stems macro (vocals, drums, bass, guitar, piano, other)
        │   ├── stage2/                       # Sub-stems (lead/backing, kick/snare/hihat/toms/cymbals/residual, sub_bass/mid_bass)
        │   └── stage3/                       # Camadas extraídas sob demanda por descrição textual
        ├── backups/
        │   └── <extraction_id>/
        │       └── source_backup.wav         # Backup atômico da faixa residual para Desfazer extração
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
    PROJECT ||--o{ EXTRACTION_BACKUP_RECORD : "undo_history"
```

### Entidades Principais
- **`Project`**:
  - Identificação: `id`, `name`, `status` (`queued`, `processing`, `ready`, `error`), `created_at`, `updated_at`.
  - Áudio: `original_filename`, `original_format`, `source_audio_path`, `master_audio_path`, `sample_rate` (`44100`), `bit_depth` (`24`), `channels` (`2`), `num_samples`, `duration_seconds`, `file_size_bytes`, `waveform_peaks`.
  - Musicalidade: `beat_grid` (inclui `bpm`, `bpm_confidence`, `time_signature_numerator`, `time_signature_denominator`, `musical_key`, `musical_scale`, `key_confidence`, `beats[]`).
  - Sessão DAW: `separation_options`, `tracks[]`, `extraction_history[]`, `discarded_layers[]`, `master_mixer`, `warnings[]`, `error_message`.
- **`Track`** (Faixas e Sub-faixas):
  - `id`, `project_id`, `parent_track_id`, `name`, `role`, `stage` (`0..3`), `color`, `order_index`, `is_subtrack`, `is_residual`, `is_leaf`, `audio_path`, `sample_rate`, `bit_depth`, `channels`, `num_samples`, `rms_dbfs`, `peak_dbfs`, `model_used`, `separation_profile`, `dereverb_applied`, `crossover_hz`, `source_prompt`, `extraction_id`, `extraction_region`, `waveform_peaks`, `mixer`, `clips[]`.
- **`TimelineClip`**, **`BeatGrid` / `BeatMarker`**, **`MixerChannelState`**, **`ExtractionBackupRecord`** e **`DiscardedLayerRecord`**.

---

## 6. Contratos de API, Streaming e Tempo Real

### 6.1 Endpoints REST (`/api/v1`)
- `GET /api/v1/system/health`: retorna estado do servidor, disponibilidade de `ffmpeg`/`ffprobe`, acelerador detectado (`cuda`/`mps`/`cpu`), flag `mock_ai_mode` e lista de `warnings[]` amigáveis.
- `POST /api/v1/projects/upload`: recebe `multipart/form-data` (WAV, MP3, FLAC) + opções (`auto_separate`, `separation_profile`, `dereverb_vocals`, `deep_synth_decomposition`), padroniza em `44.1 kHz / 24-bit` e dispara o pipeline em 3 estágios de forma assíncrona.
- `POST /api/v1/projects/{project_id}/separate`: executa ou reexecuta o pipeline completo em 3 estágios de forma assíncrona (`202 Accepted`).
- `POST /api/v1/projects/{project_id}/extract`: executa extração assíncrona sob demanda guiada por texto (`prompt`, `source_track_id`, região opcional `start_sample`/`end_sample` ou `start_seconds`/`end_seconds`), criando backup atômico para desfazer e atualizando o residual por subtração exata (`202 Accepted`).
- `POST /api/v1/projects/{project_id}/extractions/{extraction_id}/undo` e `POST /api/v1/projects/{project_id}/extractions/undo`: desfaz a extração restaurando bit-a-bit o áudio e metadados da faixa residual a partir do backup.
- `GET /api/v1/projects`: lista projetos recentes ordenados por `updated_at DESC`.
- `GET /api/v1/projects/{project_id}`: retorna o estado completo do projeto (incluindo todas as faixas, sub-faixas, histórico de extrações e camadas descartadas).
- `DELETE /api/v1/projects/{project_id}`: remove o projeto do SQLite e limpa sua pasta em disco.
- `GET /api/v1/projects/{project_id}/audio/stream`: serve `master_44100_24bit.wav` ou qualquer stem/sub-stem via `?track_id=...` com suporte completo a `Accept-Ranges: bytes` e **`HTTP 206 Partial Content`**.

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
