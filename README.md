# StemForge Studio

**StemForge Studio** é uma plataforma estilo DAW para ingestão de músicas, separação profunda em camadas sonoras por inteligência artificial e remixagem sincronizada em timeline.

Consulte [`AGENTS.md`](./AGENTS.md) para as regras permanentes de governança e invariantes de áudio (`44100 Hz`, `24-bit`, estéreo, alinhamento exato de samples) e [`ARCHITECTURE.md`](./ARCHITECTURE.md) para os detalhes de arquitetura, modelo de dados e protocolos.

## Execução Local

### Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend (React + TypeScript + Vite)
```bash
cd frontend
npm install
npm run dev
```

### Testes Automatizados (com áudio sintético em memória e `STEMFORGE_MOCK_AI=1`)
```bash
cd backend
STEMFORGE_MOCK_AI=1 pytest -v
```
