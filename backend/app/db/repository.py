"""SQLite repository and deterministic disk storage layout for StemForge Studio projects."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import aiosqlite

from app.config import Settings
from app.models.domain import Project, ProjectSummary, utc_now


class ProjectRepository:
    """Manages SQLite persistence and on-disk project folder organization."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.db_path
        self.projects_dir = settings.projects_dir

    async def initialize(self) -> None:
        """Ensure storage directories and SQLite tables exist."""
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_projects_updated_at
                ON projects (updated_at DESC)
                """
            )
            await db.commit()

    def project_root(self, project_id: str) -> Path:
        return self.projects_dir / project_id

    def ensure_project_dirs(self, project_id: str) -> dict[str, Path]:
        """Create deterministic directory tree: source/, master/, stems/stage{1,2,3}, backups/, peaks/."""
        root = self.project_root(project_id)
        dirs = {
            "root": root,
            "source": root / "source",
            "master": root / "master",
            "stems": root / "stems",
            "stems_stage1": root / "stems" / "stage1",
            "stems_stage2": root / "stems" / "stage2",
            "stems_stage3": root / "stems" / "stage3",
            "backups": root / "backups",
            "cache_transforms": root / "cache" / "transforms",
            "exports": root / "exports",
            "peaks": root / "peaks",
        }
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        return dirs

    def write_project_manifest(self, project: Project) -> Path:
        """Write portable project.json manifest alongside project audio folders."""
        root = self.project_root(project.id)
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "project.json"
        manifest_path.write_text(
            json.dumps(project.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest_path

    async def save_project(self, project: Project) -> Project:
        """Insert or update project in SQLite and mirror to project.json on disk."""
        project.updated_at = utc_now()
        payload = project.model_dump_json()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO projects (id, name, status, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    project.id,
                    project.name,
                    project.status.value,
                    project.created_at.isoformat(),
                    project.updated_at.isoformat(),
                    payload,
                ),
            )
            await db.commit()

        self.write_project_manifest(project)
        return project

    async def get_project(self, project_id: str) -> Optional[Project]:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT payload_json FROM projects WHERE id = ?",
                (project_id,),
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                return Project.model_validate_json(row[0])

    async def list_recent_projects(self, limit: int = 25) -> list[ProjectSummary]:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT payload_json FROM projects ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ) as cursor:
                rows = await cursor.fetchall()
        summaries: list[ProjectSummary] = []
        for (payload_json,) in rows:
            project = Project.model_validate_json(payload_json)
            summaries.append(ProjectSummary.from_project(project))
        return summaries

    async def delete_project(self, project_id: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            await db.commit()
            deleted = cursor.rowcount > 0

        root = self.project_root(project_id)
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
        return deleted
