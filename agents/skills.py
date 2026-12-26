"""The reusable skills library: a scanned folder of self-contained skills.

A skill is one sub-directory of ``llm_agent_dir/<skills dir>`` holding ``SKILL.md``
(a Markdown document with a small ``name:``/``description:`` frontmatter) plus any
``scripts/`` and ``references/`` files that belong to it. The store reads and indexes;
it never writes skill content — authoring happens through the skill-author sub-agent,
which gets file tools rooted at this directory.

Retrieval is hybrid: a text scan over the manifest reconciled with an embedding
query over ``name + description`` in a dedicated Chroma index (never global memory).
The index lives OUTSIDE the library root (default: ``<library>-index`` beside it),
so the library itself holds only skill folders; a pre-relocation ``.index``
directory inside a library is migrated on first open.
The manifest is rescanned on construction, so hand-written skill folders need no
registration, and through :meth:`refresh` after an author writes a skill. Embedding
or index failures degrade the search to text-only with a WARNING; they never fail a
run. This module never imports litellm.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

from agents.embeddings import embedding_function as _embedding_function
from core.config import Settings
from tools.files import operations
from tools.files.paths import PathSandbox

LOGGER = logging.getLogger(__name__)

COLLECTION_NAME = "skills"
#: Legacy directory (inside the skills dir) that used to hold the embedding
#: index; kept only to migrate existing libraries out of the library root.
INDEX_DIR = ".index"
#: Skills files are listed at most so a listing stays a bounded manifest entry.
MAX_SKILL_FILES = 100
#: How much of the SKILL.md frontmatter head is read while scanning.
_FRONTMATTER_SCAN_BYTES = 64 * 1024
#: Fallback description length when a SKILL.md has no frontmatter.
_FALLBACK_DESC_CHARS = 300
#: Weight a text match carries against a similarity score in the reconciled search.
_TEXT_SCORE_WEIGHT = 0.4
_WORD = re.compile(r"[a-z0-9]+")


class SkillStore:
    """The read/index side of the skills library: list, read and hybrid search."""

    def __init__(
        self,
        path: str | Path,
        *,
        embedding_function: Any | None = None,
        index_path: str | Path | None = None,
        recall_k: int = 5,
        recall_max_chars: int = 10_000,
        dedupe_threshold: float = 0.90,
    ) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.recall_k = max(1, int(recall_k))
        self.recall_max_chars = max(0, int(recall_max_chars))
        self.dedupe_threshold = float(dedupe_threshold)
        # The index lives OUTSIDE the library root by default (<name>-index beside
        # it): the skill-author sub-agent gets the library as its file root, and an
        # index inside it reads as part of the library structure.
        self.index_path = (
            Path(index_path) if index_path else self.path.parent / f"{self.path.name}-index"
        )
        self._sandbox = PathSandbox(self.path)
        self._skills: dict[str, dict[str, Any]] = {}
        self._collection: Any | None = None
        self._scan()
        self._open_index(embedding_function)
        self._sync_index()

    @classmethod
    def from_settings(cls, settings: Settings) -> "SkillStore":
        """Build the library at ``llm_agent_dir/<skills dir>`` from the settings."""
        folder = settings.llm_agent_skills_dir.strip() or "skills"
        path = settings.llm_agent_dir / folder
        return cls(
            path,
            embedding_function=_embedding_function(settings),
            recall_k=settings.llm_agent_skill_recall_k,
            recall_max_chars=settings.llm_agent_skill_recall_max_chars,
            dedupe_threshold=settings.llm_agent_skill_dedupe_threshold,
        )

    # ----------------------------------------------------------------- public

    def list_skills(self) -> dict[str, Any]:
        """The manifest: every skill's name, description, folder and file listing."""
        skills = [
            {
                "name": entry["name"],
                "description": entry["description"],
                "dir": entry["dir"],
                "skill_dir": self._skill_dir(entry),
                "files": entry["files"],
            }
            for entry in sorted(self._skills.values(), key=lambda item: item["name"])
        ]
        return {"action": "list", "skills": skills, "count": len(skills)}

    def read_skill(
        self,
        name: str,
        file: str = "SKILL.md",
        start_line: int = 1,
        max_lines: int = 400,
    ) -> dict[str, Any]:
        """One bounded file window from a skill's folder, plus the folder listing."""
        entry = self._find(name)
        result = operations.read_file(
            self._sandbox, f"{entry['dir']}/{(file or '').strip() or 'SKILL.md'}", start_line, max_lines
        )
        return {
            "action": "read",
            "name": entry["name"],
            "dir": entry["dir"],
            "skill_dir": self._skill_dir(entry),
            "files": entry["files"],
            **result,
        }

    def search(self, query: str, *, k: int | None = None) -> dict[str, Any]:
        """Hybrid search: text match over the manifest reconciled with embedding similarity."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        limit = self.recall_k if k is None else max(1, int(k))
        words = _WORD.findall(query.lower())

        # Reconciliation: each candidate keeps the higher of its text and embedding
        # score, and the source records which of the two searches found it (both when
        # both did). A skill found once by any search is a result.
        matched = self._text_scores(query, words)
        similar = self._embedding_scores(query)
        scores: dict[str, float] = {}
        sources: dict[str, set[str]] = {}
        for slug, score in matched.items():
            scores[slug] = score
            sources[slug] = {"text"}
        for slug, score in similar.items():
            sources.setdefault(slug, set()).add("embedding")
            if slug not in scores or score > scores[slug]:
                scores[slug] = score

        budget = self.recall_max_chars
        used = 0
        truncated = False
        results: list[dict[str, Any]] = []
        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._skills[item[0]]["name"]),
        )
        for slug, score in ranked[:limit]:
            entry = self._skills.get(slug)
            if entry is None:
                continue
            description = entry["description"]
            if budget:
                remaining = budget - used
                if remaining <= 0:
                    truncated = True
                    break
                if len(description) > remaining:
                    description = description[: max(1, remaining - 1)] + "…"
                    truncated = True
            used += len(description)
            results.append(
                {
                    "name": entry["name"],
                    "dir": entry["dir"],
                    "skill_dir": self._skill_dir(entry),
                    "description": description,
                    "files": entry["files"],
                    "score": round(score, 4),
                    "near_duplicate": score >= self.dedupe_threshold,
                    "source": "+".join(sorted(sources.get(slug, set()))) or "text",
                }
            )

        LOGGER.info("skills search query_chars=%d results=%d truncated=%s", len(query), len(results), truncated)
        return {"action": "search", "results": results, "count": len(results), "truncated": truncated}

    def refresh(self) -> dict[str, Any]:
        """Rescan the folder and re-sync the index (call after authoring a skill)."""
        self._scan()
        self._sync_index()
        LOGGER.info("skills library refreshed count=%d dir=%s", len(self._skills), self.path)
        return {"action": "refresh", "count": len(self._skills)}

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """The manifest's identity per folder, for change detection around authoring."""
        return {
            folder: {
                "name": entry["name"],
                "dir": folder,
                "mtime": entry["mtime"],
                "files": list(entry["files"]),
            }
            for folder, entry in self._skills.items()
        }

    def layout_problems(self) -> list[str]:
        """Read-only structural check of the library root (never raises).

        Reports the shape mistakes that keep a folder out of the manifest: a
        ``SKILL.md`` one level too deep (``<dir>/<name>/SKILL.md``), top-level
        entries that are not scannable skill folders, and a frontmatter ``name``
        that does not match its folder name.
        """
        problems: list[str] = []
        try:
            entries = sorted(self.path.iterdir())
        except OSError as exc:
            LOGGER.warning("skills layout check failed (%s)", exc)
            return problems
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if not entry.is_dir():
                problems.append(f"stray file at the library root: {entry.name}")
                continue
            skill_md = entry / "SKILL.md"
            if skill_md.is_file():
                self._check_frontmatter_name(entry, problems)
                continue
            nested = False
            try:
                children = sorted(entry.iterdir())
            except OSError:
                children = []
            for child in children:
                if child.is_dir() and (child / "SKILL.md").is_file():
                    nested = True
                    problems.append(
                        f"nested skill folder: {entry.name}/{child.name}/SKILL.md is one "
                        f"level too deep; move it to {child.name}/SKILL.md at the library root"
                    )
            if not nested:
                problems.append(f"directory without SKILL.md at the library root: {entry.name}/")
        return problems

    def _check_frontmatter_name(self, folder: Path, problems: list[str]) -> None:
        """Flag a frontmatter ``name`` that disagrees with the folder name."""
        try:
            with (folder / "SKILL.md").open("rb") as handle:
                head = handle.read(_FRONTMATTER_SCAN_BYTES)
            name, _ = _parse_frontmatter(head.decode("utf-8", errors="replace"))
        except OSError:
            return
        if name and name != folder.name:
            problems.append(
                f"skill folder {folder.name}/ declares name '{name}'; rename one so "
                "the folder and the frontmatter agree"
            )

    # ---------------------------------------------------------------- private

    def _skill_dir(self, entry: dict[str, Any]) -> str:
        """The skill folder as an absolute path, for running its bundled scripts."""
        return str((self.path / entry["dir"]).resolve())

    def _find(self, name: str) -> dict[str, Any]:
        wanted = (name or "").strip().lower()
        if not wanted:
            raise ValueError("read requires the skill name")
        for entry in self._skills.values():
            if wanted in (entry["name"].lower(), entry["dir"].lower()):
                return entry
        known = ", ".join(sorted(item["dir"] for item in self._skills.values())) or "(none)"
        raise ValueError(f"no skill named {name!r}; known skills: {known}")

    def _scan(self) -> None:
        """Rebuild the in-memory manifest from the folder, dropping stale entries."""
        manifest: dict[str, dict[str, Any]] = {}
        for entry in sorted(self.path.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                continue
            try:
                with skill_md.open("rb") as handle:
                    head = handle.read(_FRONTMATTER_SCAN_BYTES)
                name, description = _parse_frontmatter(head.decode("utf-8", errors="replace"))
            except OSError as exc:
                LOGGER.warning("skill %s skipped: %s", entry.name, exc)
                continue
            manifest[entry.name] = {
                "name": name or entry.name,
                "description": description,
                "dir": entry.name,
                "files": _list_skill_files(self._sandbox, entry),
                "mtime": skill_md.stat().st_mtime,
            }
        self._skills = manifest
        LOGGER.info("skills manifest scanned count=%d dir=%s", len(manifest), self.path)

    def _open_index(self, embedding_function: Any | None) -> None:
        """Open the dedicated Chroma index; None means text-only search."""
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            from chromadb.utils import embedding_functions

            self._migrate_legacy_index()
            index_dir = self.index_path
            index_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(index_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            # Any: Chroma's own default function is untyped against its generic protocol.
            collection_function: Any = (
                embedding_function or embedding_functions.DefaultEmbeddingFunction()
            )
            self._collection = client.get_or_create_collection(
                COLLECTION_NAME,
                embedding_function=collection_function,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:  # noqa: BLE001 - search degrades to text-only
            self._collection = None
            LOGGER.warning("skills embedding index unavailable (%s); search is text-only", exc)

    def _migrate_legacy_index(self) -> None:
        """Move a pre-relocation ``<library>/.index/`` out of the library root."""
        legacy = self.path / INDEX_DIR
        if not legacy.is_dir():
            return
        if self.index_path.exists():
            LOGGER.warning(
                "stale legacy skills index ignored at %s (a new index is at %s)",
                legacy,
                self.index_path,
            )
            return
        try:
            shutil.move(str(legacy), str(self.index_path))
            LOGGER.info("skills index migrated %s -> %s", legacy, self.index_path)
        except (OSError, shutil.Error) as exc:
            LOGGER.warning(
                "skills index migration failed (%s); starting a fresh index at %s",
                exc,
                self.index_path,
            )

    def _sync_index(self) -> None:
        """Upsert new/changed skills and delete ids the folder no longer holds."""
        if self._collection is None:
            return
        try:
            found = self._collection.get(include=["metadatas"])
            current = [str(item) for item in (found.get("ids") or [])]
            metadatas = found.get("metadatas") or []
            existing: dict[str, float] = {}
            for index, record_id in enumerate(current):
                metadata = metadatas[index] if index < len(metadatas) else {}
                existing[record_id] = float((metadata or {}).get("mtime") or 0.0)

            for stale in sorted(set(existing) - set(self._skills)):
                self._collection.delete(ids=[stale])
            ids: list[str] = []
            documents: list[str] = []
            metadatas_out: list[dict[str, Any]] = []
            for slug, entry in self._skills.items():
                if slug in existing and abs(existing[slug] - float(entry["mtime"])) < 1e-6:
                    continue
                ids.append(slug)
                documents.append(f"{entry['name']} {entry['description']}".strip())
                metadatas_out.append(
                    {
                        "name": entry["name"],
                        "dir": entry["dir"],
                        "mtime": float(entry["mtime"]),
                    }
                )
            if ids:
                self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas_out)
        except Exception as exc:  # noqa: BLE001 - indexing must never fail a run
            LOGGER.warning("skills index sync failed (%s); continuing with stale index", exc)

    def _text_scores(self, query: str, words: list[str]) -> dict[str, float]:
        """Word-overlap scoring over the manifest's name, description, dir and files."""
        scores: dict[str, float] = {}
        if not words:
            return scores
        for slug, entry in self._skills.items():
            surface = " ".join(
                [
                    entry["name"],
                    entry["description"],
                    entry["dir"],
                    " ".join(entry["files"]),
                ]
            ).lower()
            hits = sum(1 for word in words if word in surface)
            if hits:
                scores[slug] = _TEXT_SCORE_WEIGHT * hits / len(words)
        return scores

    def _embedding_scores(self, query: str) -> dict[str, float]:
        """Top-``recall_k`` similarity scores; empty when the index is unavailable."""
        if self._collection is None:
            return {}
        total = int(self._collection.count())
        if total == 0:
            return {}
        try:
            result = self._collection.query(
                query_texts=[query], n_results=min(self.recall_k, total)
            )
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
        except Exception as exc:  # noqa: BLE001 - a broken query degrades to text
            LOGGER.warning("skills embedding query failed (%s); results are text-only", exc)
            return {}
        scores: dict[str, float] = {}
        for index, slug in enumerate(ids):
            distance = distances[index] if index < len(distances) else None
            if distance is None:
                continue
            similarity = max(0.0, 1.0 - float(distance))
            if similarity > 0:
                scores[str(slug)] = similarity
        return scores


def _parse_frontmatter(text: str) -> tuple[str, str]:
    """The ``(name, description)`` of a SKILL.md, from its frontmatter or its head.

    A minimal ``key: value`` scan between ``---`` fences — no YAML dependency. Without
    a frontmatter the description falls back to the first prose line, so a hand-written
    skill still shows up meaningfully in the manifest.
    """
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        lines = text.splitlines()
        end = None
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                end = index
                break
        if end is not None:
            for line in lines[1:end]:
                if ":" in line:
                    key, _, value = line.partition(":")
                    meta[key.strip().lower()] = value.strip()
            body = "\n".join(lines[end + 1 :])
    description = meta.get("description", "").strip()
    if not description:
        for line in body.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                description = stripped[:_FALLBACK_DESC_CHARS]
                break
    return meta.get("name", "").strip(), description


#: Directories skipped in a skill's file listing: environment/build noise that
#: would otherwise fill the bounded listing (a skill venv alone is thousands).
_SKILL_LISTING_SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", ".mypy_cache"}


def _list_skill_files(sandbox: PathSandbox, folder: Path) -> list[str]:
    """The bounded relative file listing of one skill folder.

    Skips environment/build directories (venv, caches) so a skill with its own
    virtualenv still shows its real files instead of venv internals.
    """
    files: list[str] = []
    for root, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(name for name in dirnames if name not in _SKILL_LISTING_SKIP_DIRS)
        for filename in sorted(filenames):
            if filename.endswith(".pyc"):
                continue
            relative = (Path(root) / filename).relative_to(folder)
            files.append(f"{folder.name}/{relative.as_posix()}")
            if len(files) >= MAX_SKILL_FILES:
                return files
    return files