"""On-demand partial audio streaming with full HTTP Range (206 Partial Content) support."""

from __future__ import annotations

from pathlib import Path
from typing import AsyncIterator, Optional

import aiofiles
from fastapi import HTTPException, status
from fastapi.responses import StreamingResponse

from app.config import STREAM_CHUNK_SIZE_BYTES


def parse_range_header(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse an HTTP Range header ('bytes=start-end') into inclusive (start, end) byte bounds."""
    if file_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="O arquivo de áudio está vazio.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    cleaned = range_header.strip()
    if not cleaned.startswith("bytes="):
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Cabeçalho Range inválido; unidade suportada: bytes.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    range_spec = cleaned[len("bytes=") :].split(",")[0].strip()
    if "-" not in range_spec:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Formato de intervalo Range inválido.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    start_str, end_str = range_spec.split("-", 1)
    try:
        if start_str == "":
            # Suffix range: bytes=-500
            suffix_length = int(end_str)
            if suffix_length <= 0:
                raise ValueError("Invalid suffix length")
            start = max(0, file_size - suffix_length)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str != "" else file_size - 1
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Valores numéricos de Range inválidos.",
            headers={"Content-Range": f"bytes */{file_size}"},
        ) from exc

    if start < 0 or start >= file_size or end < start:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Intervalo solicitado fora dos limites do arquivo.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    end = min(end, file_size - 1)
    return start, end


async def _iter_file_range(
    file_path: Path,
    start: int,
    end: int,
    chunk_size: int = STREAM_CHUNK_SIZE_BYTES,
) -> AsyncIterator[bytes]:
    remaining = (end - start) + 1
    async with aiofiles.open(file_path, "rb") as f:
        await f.seek(start)
        while remaining > 0:
            to_read = min(chunk_size, remaining)
            chunk = await f.read(to_read)
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def build_audio_stream_response(
    file_path: Path,
    range_header: Optional[str],
    media_type: str = "audio/wav",
) -> StreamingResponse:
    """Return a 206 Partial Content stream when Range is requested, or 200 OK otherwise."""
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Arquivo de áudio padronizado não encontrado.",
        )

    file_size = file_path.stat().st_size

    if range_header:
        start, end = parse_range_header(range_header, file_size)
        content_length = (end - start) + 1
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Cache-Control": "no-cache",
        }
        return StreamingResponse(
            _iter_file_range(file_path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            headers=headers,
            media_type=media_type,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(
        _iter_file_range(file_path, 0, max(0, file_size - 1)),
        status_code=status.HTTP_200_OK,
        headers=headers,
        media_type=media_type,
    )
