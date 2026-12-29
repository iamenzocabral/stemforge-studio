# StemForge Studio

**StemForge Studio** é uma estação de trabalho de áudio (DAW) e separação sonora profunda por inteligência artificial projetada para receber qualquer música (WAV, MP3 ou FLAC), decompô-la em mais de 12 camadas especializadas com alinhamento exato de fase (`44100 Hz / 24-bit / Estéreo`), editar e remixar em uma timeline multitrack em tempo real e renderizar arquivos finais de estúdio com limitador true-peak em `-1.0 dBTP`.

---

## Principais Recursos

- **Invariante de Fase e Sincronização (`AGENTS.md`):** todo master padronizado e todo stem/sub-stem gerado mantém exatamente `44100 Hz`, `24-bit PCM_24`, estéreo e a mesma contagem de samples (`num_samples`) do arquivo original padronizado.
- **Pipeline de Separação em 3 Estágios (12+ camadas):**
  - **Estágio 1 (Macro — 6 stems):** `Vocais`, `Bateria`, `Baixo`, `Guitarra`, `Piano` e `Outros Elementos` com perfis selecionáveis (`Rápido`, `Equilibrado`, `Máximo`).
  - **Estágio 2 (Sub-separação automática):** voz principal e harmonias com opção de redução de reverberação (`dereverb`), bateria em 6 camadas (`Bumbo`, `Caixa`, `Chimbal`, `Tons`, `Pratos/Percussões` e `Resíduo Percussivo`) e baixo dividido em **fase linear em 90 Hz** (`Sub-Bass` e `Baixo Médio/Synth Bass` com erro de reconstrução `< -60 dB`).
  - **Estágio 3 (Extração guiada por texto):** extrai qualquer som adicional (`Synth Lead`, `Pad`, `Arpejo`, `Solo de Guitarra`, `Metais`, `Cordas`, `Ad-Libs`, `Risers/FX`, `Percussões` ou prompt livre PT/EN) na faixa inteira ou na região de loop, atualizando o residual por subtração exata com backup atômico para **Desfazer** e descarte automático de camadas silenciosas abaixo de `-48 dBFS`.
- **Cérebro Rítmico e Harmônico Automático:** detecção de BPM ($\pm 1\text{ BPM}$) com correção $\div 2$ / $\times 2$ e ajuste do compasso 1, detecção de tonalidade/escala analisando estritamente a soma das faixas harmônicas **sem a bateria**, detecção automática de seções (`Introdução`, `Verso`, `Refrão`, `Drop`, `Ponte`, `Encerramento`) e picos de forma de onda pré-calculados em 3 resoluções (`overview` / `medium` / `detail`).
- **Motor Multitrack Web Audio & Estação DAW Responsiva:** 15+ faixas sincronizadas, agendador preditivo com micro-fades anti-clique, loop arrastável, metrônomo sincronizado, pastas expansíveis coloridas, encaixe na grade de `1/16` até `4 compassos`, seleção em bloco multi-faixa, cortes/bordas/fades visuais, histórico de 100 passos de Desfazer/Refazer, console de mixer completo (faders em curva natural dB, pan, Mute/Solo múltiplos, EQ 3 bandas, filtro DJ bipolar, medição a 60 fps e limitador suave no master).
- **Transformações Offline em Cache & Renderização Final:** pitch-shift (`-12` a `+12` semitons), time-stretch (`0.5x` a `2.0x` via Rubber Band sem artefatos robóticos) e reversão em cache; renderizador `float64` com limitador true-peak em **`-1.0 dBTP`** exportando Mixagem Completa (`WAV 24-bit`, `FLAC`, `MP3 320 kbps`), Região de Loop ou Pacote `.ZIP` de faixas ativas.

---

## Requisitos de Máquina

| Componente | Mínimo (CPU / Modo Leve) | Recomendado (Estúdio / GPU) |
| :--- | :--- | :--- |
| **Sistema Operacional** | Linux (Ubuntu 22.04+), macOS 13+ ou Windows 10/11 | Linux x86_64 ou macOS Apple Silicon (M1/M2/M3/M4) |
| **CPU** | 4 núcleos modernos (x86_64 ou ARM64) | 8+ núcleos |
| **Memória RAM** | 8 GB | 16 GB ou mais |
| **GPU (Opcional)** | Não obrigatória (fallback automático para CPU) | NVIDIA com CUDA (6 GB+ VRAM) ou Apple Silicon (MPS) |
| **Armazenamento** | 2 GB livres (arquivos 24-bit ocupam ~16 MB/min por stem) | SSD NVMe com 10 GB+ livres |
| **Ferramentas** | Python 3.11+, Node.js 20+, `libsndfile` | **FFmpeg 6+** (com `libmp3lame` e `librubberband`) |

> **Observação sobre FFmpeg:** se o `ffmpeg` não estiver instalado, o sistema exibe um aviso amigável na interface e continua processando arquivos WAV/FLAC via motor Python nativo. Para suporte completo a MP3 (entrada e saída 320 kbps) e time-stretch/pitch-shift via `rubberband`, instale o FFmpeg:
> - **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1`
> - **macOS (Homebrew):** `brew install ffmpeg libsndfile`
> - **Windows (Winget):** `winget install Gyan.FFmpeg`

---

## Como Aproveitar Aceleração por GPU

O StemForge Studio detecta automaticamente o melhor acelerador de hardware disponível na ordem **`CUDA (NVIDIA)` → `MPS (Apple Silicon)` → `CPU`** e libera memória RAM e VRAM (`gc.collect()` + `torch.cuda.empty_cache()` / `torch.mps.empty_cache()`) entre os estágios 1, 2 e 3.

### 1. GPU NVIDIA (CUDA — Linux / Windows)
Certifique-se de ter o driver NVIDIA atualizado (`nvidia-smi`) e instale o PyTorch com suporte CUDA no mesmo ambiente Python do backend:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Apple Silicon (M1 / M2 / M3 / M4 — macOS MPS)
No macOS ARM64, basta instalar o PyTorch padrão (suporte MPS nativo):
```bash
pip install torch torchaudio
```

### 3. Modo Simulado Rápido (Testes, CI e Desenvolvimento Sem Modelos Pesados)
Para rodar todo o pipeline de 3 estágios instantaneamente em CPU sem baixar pesos de modelos neurais (mantendo rigorosamente o invariante de `44100 Hz / 24-bit / Stereo` e contagem exata de samples), defina a variável de ambiente:
```bash
export STEMFORGE_MOCK_AI=1
```

---

## Instalação e Inicialização Rápida

### 1. Clonar o repositório
```bash
git clone https://github.com/iamenzocabral/stemforge-studio.git
cd stemforge-studio
```

### 2. Instalar e iniciar o Backend (Motor de Áudio e IA)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Iniciar servidor FastAPI na porta 8000 (use STEMFORGE_MOCK_AI=1 para modo simulado rápido)
STEMFORGE_MOCK_AI=1 uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Instalar e iniciar o Frontend (Estação DAW)
Em um segundo terminal:
```bash
cd frontend
npm install
npm run dev
```
Acesse **`http://127.0.0.1:5173`** no navegador. O proxy do Vite encaminha automaticamente `/api` e WebSockets para o backend na porta `8000`.

---

## Variáveis de Ambiente

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `STEMFORGE_DATA_DIR` | `./data` | Pasta raiz dos projetos, cache de transformações, exportações e banco SQLite. |
| `STEMFORGE_MOCK_AI` | `0` | `1` ativa o motor simulado determinístico sem baixar modelos pesados. |
| `STEMFORGE_FFMPEG_BIN` | `ffmpeg` | Caminho opcional para o binário FFmpeg. |
| `STEMFORGE_FFPROBE_BIN` | `ffprobe` | Caminho opcional para o binário FFprobe. |
| `STEMFORGE_HOST` | `127.0.0.1` | Host do servidor FastAPI. |
| `STEMFORGE_PORT` | `8000` | Porta HTTP/WebSocket do servidor FastAPI. |

---

## Atalhos de Teclado da Estação DAW

| Atalho | Ação |
| :--- | :--- |
| `Espaço` / `Shift + Espaço` | Reproduzir / Pausar · Parar |
| `Home` ou `0` | Voltar playhead ao início |
| `L` / `M` | Alternar Loop / Alternar Metrônomo |
| `V` / `C` / `B` | Ferramenta Mover · Cortar no Beat · Seleção em Bloco Multi-faixa |
| `Ctrl + D` / `Delete` | Duplicar clip(s) selecionado(s) · Apagar clip(s) |
| `Shift + M` / `R` | Silenciar clip(s) · Reverter áudio do clip |
| `Ctrl + Z` / `Ctrl + Shift + Z` (`Ctrl + Y`) | Desfazer · Refazer (até 100 passos) |

---

## Testes Automatizados e Build

### Suíte Completa do Backend (`pytest` — áudio sintético em memória)
```bash
cd backend
STEMFORGE_MOCK_AI=1 pytest -v
```
Valida ingestão/padronização `44100 Hz / 24-bit`, streaming `206 Partial Content`, WebSocket em tempo real, pipeline de 3 estágios (`< -60 dB` no crossover de baixo em `90 Hz`, reconstrução de 2 extrações + residual, descarte `< -48 dBFS`, desfazer), analisador de `128 BPM` e tonalidade harmônica sem bateria, transformações offline em cache (`-12/+12 st`, `0.5x/2.0x`, reversão dupla) e renderização final com limitador `-1.0 dBTP`.

### Testes Unitários e Build do Frontend (`vitest` + `tsc` + `vite`)
```bash
cd frontend
npm test
npx tsc --noEmit
npm run build
```

---

## Documentação de Engenharia
- [`AGENTS.md`](./AGENTS.md) — Governança permanente e invariantes obrigatórios do projeto.
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Decisões arquiteturais (ADRs), modelo de dados, layout em disco e protocolos REST/WebSocket.
