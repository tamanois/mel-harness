"""The ``FileTools`` façade wiring schemas to sandboxed handlers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.files import operations
from tools.files.paths import FullSandbox, PathSandbox
from tools.files.render import (
    render_edit_receipt,
    render_list_files,
    render_read_window,
    render_search_content,
    render_search_names,
)
from tools.files.router import RoutedSandbox
from tools.files.schemas import TOOL_SCHEMAS
from tools.files.search import search_content, search_names
from tools.spec import ToolSet, ToolSpec


def _mode_schemas(
    schemas: list[dict[str, Any]], access_mode: str
) -> list[dict[str, Any]]:
    """Return schema copies whose path wording matches the access mode.

    In full mode the same tools accept absolute paths, so the descriptions the model
    reads must say so; limited mode keeps the original wording untouched.
    """
    if access_mode != "full":
        return schemas

    def patch(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(
                "relative to the workspace root",
                "relative to the workspace root or absolute",
            ).replace(
                "inside the agent workspace",
                "inside the agent workspace or anywhere on the system",
            )
        if isinstance(value, dict):
            return {key: patch(item) for key, item in value.items()}
        if isinstance(value, list):
            return [patch(item) for item in value]
        return value

    return [patch(schema) for schema in schemas]


class FileTools:
    """A set of file handlers confined to the shared workspace plus task storage.

    With ``task_root`` set, the reserved ``.task/`` prefix routes to that
    directory while every other path stays in ``root`` (the shared workspace).
    Without it, all paths stay in ``root`` -- the original single-root behaviour.
    """

    def __init__(
        self,
        root: str | Path,
        task_root: str | Path | None = None,
        *,
        access_mode: str = "limited",
    ) -> None:
        self.access_mode = access_mode
        if task_root is None:
            self.sandbox: PathSandbox | RoutedSandbox = (
                FullSandbox(root) if access_mode == "full" else PathSandbox(root)
            )
            self.task_sandbox: PathSandbox | None = None
        else:
            routed = RoutedSandbox(root, task_root, access_mode=access_mode)
            self.sandbox = routed
            self.task_sandbox = routed.task

    @property
    def root(self) -> Path:
        """The resolved default root (the shared workspace)."""
        return self.sandbox.root

    @property
    def workspace_sandbox(self) -> PathSandbox:
        """The workspace-only sandbox (no .task/ routing), used to confine a command cwd."""
        if isinstance(self.sandbox, RoutedSandbox):
            return self.sandbox.workspace
        return self.sandbox

    @property
    def tools(self) -> list[dict[str, Any]]:
        """The tool schemas declared by this toolbox."""
        return self.toolset().schemas

    @property
    def handlers(self) -> dict[str, Callable[..., Any]]:
        """The handler map expected by ``LLMClient.complete(..., handlers=...)``."""
        return self.toolset().handlers

    def toolset(self) -> ToolSet:
        """Every file tool as one value, schema and handler paired by construction."""
        handlers = self._handler_map()
        specs: list[ToolSpec] = []
        for schema in _mode_schemas(TOOL_SCHEMAS, self.access_mode):
            name = str((schema.get("function") or {}).get("name"))
            handler = handlers.get(name)
            if handler is None:
                raise ValueError(f"file tool {name!r} declares a schema but no handler")
            specs.append(ToolSpec.from_schema(schema, handler))
        return ToolSet.of(*specs)

    def _handler_map(self) -> dict[str, Callable[..., Any]]:
        return {
            "list_files": self.list_files_for_model,
            "search_names": self.search_names_for_model,
            "search_content": self.search_content_for_model,
            "read_file": self.read_file_for_model,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "create_directory": self.create_directory,
            "delete_path": self.delete_path,
            "move_path": self.move_path,
        }

    def list_files(self, path: str = ".", recursive: bool = False) -> dict[str, Any]:
        """List entries under ``path`` as structured data (web API, skills)."""
        return operations.list_files(self.sandbox, path, recursive)

    def list_files_for_model(self, path: str = ".", recursive: bool = False) -> str:
        """List entries as compact text for the model."""
        return render_list_files(operations.list_files(self.sandbox, path, recursive))

    def search_names(
        self, query: str, path: str = ".", max_results: int = 50, match: str = "substring"
    ) -> dict[str, Any]:
        """Search file and directory names as structured data."""
        return search_names(self.sandbox, query, path, max_results, match)

    def search_names_for_model(
        self, query: str, path: str = ".", max_results: int = 50, match: str = "substring"
    ) -> str:
        """Search names and render compact entries for the model."""
        return render_search_names(
            search_names(self.sandbox, query, path, max_results, match)
        )

    def search_content(
        self, query: str, path: str = ".", max_results: int = 20, include: str = ""
    ) -> dict[str, Any]:
        """Search inside text files as structured data."""
        return search_content(self.sandbox, query, path, max_results, include)

    def search_content_for_model(
        self, query: str, path: str = ".", max_results: int = 20, include: str = ""
    ) -> str:
        """Search content and render grep-like lines for the model."""
        return render_search_content(
            search_content(self.sandbox, query, path, max_results, include)
        )

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 200) -> dict[str, Any]:
        """Read a bounded UTF-8 line window as structured data (web API, skills)."""
        return operations.read_file(self.sandbox, path, start_line, max_lines)

    def read_file_for_model(self, path: str, start_line: int = 1, max_lines: int = 200) -> str:
        """Read a bounded line window rendered with display-only line numbers."""
        return render_read_window(operations.read_file(self.sandbox, path, start_line, max_lines))

    def read_bytes(self, path: str) -> dict[str, Any]:
        """Read a regular file byte-for-byte (the download endpoint's source)."""
        return operations.read_file_bytes(self.sandbox, path)

    def write_file(
        self, path: str, content: str, append: bool = False, overwrite: bool = False
    ) -> dict[str, Any]:
        """Create, append to, or (with ``overwrite``) replace a UTF-8 text file."""
        return operations.write_file(self.sandbox, path, content, append, overwrite)

    def edit_file(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        """Replace an exact text slice; returns a rendered receipt of the change."""
        result = operations.edit_file(self.sandbox, path, old_string, new_string, replace_all)
        return render_edit_receipt(result)

    def create_directory(self, path: str) -> dict[str, Any]:
        """Create a directory and any missing parents."""
        return operations.create_directory(self.sandbox, path)

    def delete_path(self, path: str, recursive: bool = False) -> dict[str, Any]:
        """Delete a file, symlink or directory inside the workspace."""
        return operations.delete_path(self.sandbox, path, recursive)

    def move_path(self, source: str, destination: str) -> dict[str, Any]:
        """Move or rename an entry, preserving symlinks without following them."""
        return operations.move_path(self.sandbox, source, destination)
