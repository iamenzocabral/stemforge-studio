# AGENTS.md — Governança Permanente do StemForge Studio

Este documento estabelece as regras obrigatórias, invariantes técnicos e padrões de engenharia que **todos os colaboradores humanos e agentes de IA** devem respeitar ao desenvolver, modificar ou testar o **StemForge Studio**.

---

## 1. Missão e Escopo do Software

O **StemForge Studio** é uma estação de trabalho de áudio (DAW) voltada à ingestão de qualquer música, separação sonora profunda em camadas e sub-camadas por inteligência artificial e reorganização/remixagem sincronizada em uma timeline de baixa latência.

---

## 2. Invariantes Obrigatórios (NUNCA VIOLAR)

### 2.1 Invariante de Áudio — Sincronização e Alinhamento de Fase Perfeitos
Todo arquivo de áudio padronizado (master) e **todo stem ou sub-stem gerado** no StemForge Studio **DEVE** cumprir simultaneamente todas as quatro restrições abaixo:

1. **Taxa de amostragem interna fixa:** exatamente `44100 Hz` (`TARGET_SAMPLE_RATE = 44100`).
2. **Profundidade de bits fixa:** exatamente `24 bits` PCM assinado (`PCM_24` / `pcm_s24le`, `TARGET_BIT_DEPTH = 24`).
3. **Layout de canais fixo:** exatamente `2 canais` (estéreo, `TARGET_CHANNELS = 2`).
4. **Contagem exata de samples (`num_samples`):** todo stem e sub-stem gerado **DEVE** possuir **exatamente o mesmo número de samples (frames)** do arquivo master padronizado do projeto:
   ```python
   assert stem.sample_rate == 44100
   assert stem.bit_depth == 24
   assert stem.channels == 2
   assert stem.num_samples == project.master_num_samples
   ```

**Consequências obrigatórias de implementação:**
- Qualquer modelo de IA que opere internamente em outra taxa (ex.: `48000 Hz`) ou adicione padding de janela STFT/MDCT **DEVE** reamostrar de volta para `44100 Hz` e ajustar o comprimento com precisão de sample (recorte ou zero-padding controlado no final) antes de persistir em disco.
- Nenhum stem pode ser gravado em formatos com perda (MP3, OGG, AAC) como fonte primária de mixagem na timeline; o formato interno de trabalho é sempre WAV `PCM_24` sem compressão.
- Todo pipeline de áudio deve passar pelo validador central (`validate_audio_invariant` em `backend/app/audio/processor.py`) antes de marcar qualquer etapa como concluída.

### 2.2 Execução de IA — Hardware Automático e Modo Simulado Rápido
Todo módulo de processamento pesado de IA (separação de stems, sub-separação, detecção neural de batidas/BPM/tonalidade):

1. **Detecção automática de acelerador:** deve detectar automaticamente o melhor dispositivo disponível na ordem:
   `CUDA (NVIDIA GPU)` → `MPS (Apple Silicon GPU)` → `CPU` (fallback transparente).
2. **Modo simulado rápido via variável de ambiente:** deve suportar a variável de ambiente **`STEMFORGE_MOCK_AI`** (`"1"`, `"true"`, `"yes"`):
   - Quando `STEMFORGE_MOCK_AI=1`, **nenhum peso pesado de modelo pode ser baixado ou carregado**.
   - O modo simulado deve produzir saídas determinísticas e rápidas em memória/CPU (ex.: separação por bancos de filtros/espectro ou partição de sinal) que **obedeçam rigorosamente ao invariante 2.1** (`44100 Hz`, `24 bits`, estéreo e `stem.num_samples == master.num_samples`).
   - Toda suíte de testes automatizados e pipelines de CI devem rodar com `STEMFORGE_MOCK_AI=1` por padrão.

### 2.3 Cobertura Obrigatória do Modelo de Dados
O modelo de dados persistido (SQLite + `project.json` + contratos Pydantic/TypeScript) **DEVE** cobrir permanentemente todas as entidades abaixo, sem omissões:
- **Projeto (`Project`)**: metadados do áudio master (`sample_rate`, `bit_depth`, `channels`, `num_samples`, `duration_seconds`), estado de processamento, BPM, fórmula de compasso, tonalidade/escala e grade de batidas.
- **Faixas e Sub-faixas (`Track`)**: suporte nativo a hierarquia (`parent_track_id`) para permitir camadas principais (ex.: `vocals`, `drums`, `bass`, `other`) e sub-camadas (ex.: `lead_vocals`, `backing_vocals`, `kick`, `snare`, `hihat`, `guitar`, `piano`, `synth`).
- **Clips na Timeline (`TimelineClip`)**: posicionamento exato em samples e batidas, duração, offset de leitura na fonte, ganho em dB, fade-in/fade-out em samples, time-stretch, pitch-shift e mute.
- **Grade de Batidas, BPM e Tonalidade (`BeatGrid`, `BeatMarker`)**: BPM com confiança, fórmula de compasso (`numerator/denominator`), tonalidade musical (`musical_key`, `musical_scale`), e marcadores de batidas com índice, timestamp, posição exata em samples, número do compasso e flag `is_downbeat`.
- **Ajustes de Mixer (`MixerChannelState`)**: volume em dB, pan (`-1.0` a `+1.0`), mute, solo, EQ de 3 bandas (`eq_low_db`, `eq_mid_db`, `eq_high_db`), filtros passa-alta/passa-baixa (`high_pass_hz`, `low_pass_hz`), envios (`send_reverb`, `send_delay`) e inversão de fase (`phase_invert`).

### 2.4 Resiliência a Ferramentas Externas de Áudio
- Ferramentas externas como `ffmpeg` e `ffprobe` devem ser verificadas dinamicamente em tempo de execução.
- Se alguma ferramenta estiver ausente, o sistema **nunca deve falhar silenciosamente ou retornar stack traces crus ao usuário**: deve expor avisos estruturados e amigáveis via API (`/api/v1/system/health`) e via canal WebSocket em tempo real, explicando o impacto e como instalar a ferramenta.
- Arquivos WAV não comprimidos devem poder ser padronizados mesmo sem `ffmpeg` usando fallback nativo Python (`soundfile`/`scipy`/`numpy`).

---

## 3. Regras de Arquitetura e Organização do Código

1. **Separação Backend / Frontend:**
   - `backend/`: Python 3.12 + FastAPI + Pydantic v2 + SQLite (`aiosqlite`). Toda lógica pesada de DSP, ingestão, fila assíncrona, streaming `Range` e IA vive aqui.
   - `frontend/`: React + TypeScript + Vite + Vanilla CSS + Web Audio API. Toda lógica de interface, visualização em tempo real e playback sincronizado vive aqui.
2. **Contratos Tipados:**
   - Qualquer alteração em schemas Pydantic (`backend/app/models/domain.py`) deve ser espelhada imediatamente em `frontend/src/types/studio.ts`.
3. **Sem Bloqueio do Event Loop:**
   - Conversões de áudio, cálculo de picos de waveform e inferência de IA **nunca** podem bloquear a thread principal do `asyncio`/FastAPI. Devem executar em fila assíncrona com worker em executor de thread/processo.
4. **Organização Determinística em Disco:**
   - Cada projeto reside em `<STEMFORGE_DATA_DIR>/projects/<project_id>/` com os diretórios padronizados: `source/`, `master/`, `stems/`, `peaks/` e o manifesto `project.json`.
5. **Streaming Parcial Sob Demanda:**
   - O endpoint de áudio deve sempre responder com `Accept-Ranges: bytes` e suportar `HTTP 206 Partial Content` para reprodução e seek imediatos sem baixar o arquivo inteiro.

---

## 4. Padrões de Qualidade e Validação Antes de Qualquer Entrega

Antes de concluir qualquer etapa ou abrir PR, o agente ou desenvolvedor deve validar:

1. **Testes Automatizados (`pytest`):**
   - Devem rodar sem arquivos externos de áudio versionados no Git, utilizando **áudio sintético gerado em memória**.
   - Devem validar: padronização para `44100 Hz / 24-bit / Stereo`, invariante de `num_samples`, persistência do modelo completo, fila assíncrona, streaming `206 Partial Content`, WebSocket em tempo real, modo `STEMFORGE_MOCK_AI=1` e avisos amigáveis de ferramentas ausentes.
2. **Compilação Limpa:**
   - Frontend: `npx tsc --noEmit` e `npm run build` sem erros.
   - Backend: suíte `pytest` passando 100%.
3. **Verificação Visual e de Console:**
   - Interfaces novas ou alteradas devem ser validadas no navegador integrado confirmando layout íntegro, interações funcionais e **zero erros no console do navegador**.

---

## 5. Variáveis de Ambiente Padronizadas

| Variável | Padrão | Finalidade |
| :--- | :--- | :--- |
| `STEMFORGE_DATA_DIR` | `./data` | Diretório raiz de armazenamento de projetos e banco SQLite. |
| `STEMFORGE_MOCK_AI` | `0` (`1` em testes) | Ativa o motor de IA simulado rápido sem baixar modelos pesados. |
| `STEMFORGE_FFMPEG_BIN` | `ffmpeg` | Caminho opcional/override do executável FFmpeg (útil em testes de ausência). |
| `STEMFORGE_FFPROBE_BIN` | `ffprobe` | Caminho opcional/override do executável FFprobe. |
| `STEMFORGE_HOST` | `127.0.0.1` | Host de bind do servidor FastAPI. |
| `STEMFORGE_PORT` | `8000` | Porta HTTP/WebSocket do servidor FastAPI. |
