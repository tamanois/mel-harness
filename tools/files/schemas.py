"""Tool schemas advertised by the sandboxed file tools."""

from __future__ import annotations

from typing import Any

LIST_FILES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List files and directories inside the agent workspace. Paths are relative to the workspace root.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to the workspace root.",
                    "default": ".",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Also list nested entries; symlinked directories are not traversed.",
                    "default": False,
                },
            },
            "required": [],
        },
    },
}

SEARCH_NAMES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_names",
        "description": "Search file and directory names inside the agent workspace. Use match='glob' with a shell-style pattern such as '*.md' to target a file type, or the default substring for a loose lookup.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Case-insensitive name substring, or a shell-style pattern when match='glob'.",
                },
                "match": {
                    "type": "string",
                    "description": "How to compare names: 'substring' or 'glob'.",
                    "default": "substring",
                },
                "path": {
                    "type": "string",
                    "description": "Directory to start from, relative to the workspace root.",
                    "default": ".",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching entries to return.",
                    "default": 50,
                },
            },
            "required": ["query"],
        },
    },
}

SEARCH_CONTENT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_content",
        "description": "Search inside text files under a workspace path using a case-insensitive literal substring. Returns file, line number and snippet.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Case-insensitive content substring."},
                "path": {
                    "type": "string",
                    "description": "File or directory to search, relative to the workspace root.",
                    "default": ".",
                },
                "include": {
                    "type": "string",
                    "description": "Only search files whose relative path matches this shell-style pattern, e.g. '*.md' or 'docs/*.md'. Empty searches every file.",
                    "default": "",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching lines to return.",
                    "default": 20,
                },
            },
            "required": ["query"],
        },
    },
}

READ_FILE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a bounded line window from a file inside the agent workspace. Any file type can be read; text is decoded as UTF-8 and binary content is returned with replacement characters and flagged with binary=true.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
                "start_line": {
                    "type": "integer",
                    "description": "First line to return, 1-based.",
                    "default": 1,
                },
                "max_lines": {
                    "type": "integer",
                    "description": "Maximum number of lines to return.",
                    "default": 200,
                },
            },
            "required": ["path"],
        },
    },
}

WRITE_FILE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Create a new UTF-8 text file inside the agent workspace; parent directories are created automatically. An existing file is never replaced unless overwrite=true: use edit_file for a targeted change instead.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
                "content": {"type": "string", "description": "Text to write."},
                "append": {
                    "type": "boolean",
                    "description": "Append instead of creating the file.",
                    "default": False,
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Replace the file when it already exists. Only set this when replacing the whole file is intended.",
                    "default": False,
                },
            },
            "required": ["path", "content"],
        },
    },
}

EDIT_FILE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Edit an existing UTF-8 text file by replacing, inserting or deleting whole lines. Read the file first; line numbers are 1-based and end_line is inclusive.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "First affected line, 1-based.",
                },
                "end_line": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Last line removed, inclusive; use start_line - 1 to insert before start_line.",
                },
                "content": {
                    "type": "string",
                    "description": "Replacement text. Empty string deletes the selected range.",
                },
            },
            "required": ["path", "start_line", "end_line", "content"],
        },
    },
}

CREATE_DIRECTORY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "create_directory",
        "description": "Create a directory, including parent directories, inside the agent workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path relative to the workspace root."}
            },
            "required": ["path"],
        },
    },
}

DELETE_PATH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delete_path",
        "description": "Delete a file, symlink or directory inside the agent workspace. Directories must be empty unless recursive=true.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace root."},
                "recursive": {
                    "type": "boolean",
                    "description": "Delete a non-empty directory and its contents.",
                    "default": False,
                },
            },
            "required": ["path"],
        },
    },
}

MOVE_PATH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "move_path",
        "description": "Move or rename a file, directory or symlink inside the agent workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Existing path relative to the workspace root."},
                "destination": {"type": "string", "description": "New path relative to the workspace root."},
            },
            "required": ["source", "destination"],
        },
    },
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    LIST_FILES_TOOL,
    SEARCH_NAMES_TOOL,
    SEARCH_CONTENT_TOOL,
    READ_FILE_TOOL,
    WRITE_FILE_TOOL,
    EDIT_FILE_TOOL,
    CREATE_DIRECTORY_TOOL,
    DELETE_PATH_TOOL,
    MOVE_PATH_TOOL,
]
