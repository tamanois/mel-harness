"""Tool schemas advertised by the sandboxed file tools."""

from __future__ import annotations

from typing import Any

LIST_FILES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List files and directories inside the agent workspace. Paths are relative to the workspace root. Returns a text header plus one line per entry: '[dir] path', '[file] path (size, modified)' or '[link] path'.",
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
        "description": "Search file and directory names inside the agent workspace. Returns a text header plus matching entry lines. Use match='glob' with a shell-style pattern such as '*.md' to target a file type, or the default substring for a loose lookup.",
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
                    "description": "Maximum number of entries.",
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
        "description": "Search inside text files under a workspace path using a case-insensitive literal substring. Returns a text header plus matches formatted 'path:line: snippet'.",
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
                    "description": "Only search files matching this glob pattern, e.g. '*.md' or 'docs/*.md'.",
                    "default": "",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matching lines.",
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
        "description": "Read a bounded line window from a file inside the agent workspace. Returns a text header plus numbered lines formatted 'NNN | text'; the numbers are display-only and are never part of the file, so do not copy the gutter into edit_file arguments. Any file type can be read; text is decoded as UTF-8 and binary content is returned with replacement characters and flagged with binary=true.",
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
                    "description": "Maximum lines to return.",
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
                    "description": "Replace an existing file (only when replacing the whole file is intended).",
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
        "description": "Edit an existing UTF-8 text file by replacing an exact text slice. Read the file first. old_string must match exactly (line endings are normalized, all other characters including indentation must match) and occur exactly once unless replace_all=true; add surrounding lines if the text is repeated. The result shows the edited lines, so there is no need to re-read the file. Never include read_file's 'N | ' line-number gutter in old_string or new_string.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
                "old_string": {
                    "type": "string",
                    "description": "Exact existing text to replace, without line-number prefixes. Include enough surrounding lines to make it unique.",
                },
                "new_string": {
                    "type": "string",
                    "description": "Replacement text; an empty string deletes the matched text.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every occurrence instead of requiring a unique match.",
                    "default": False,
                },
            },
            "required": ["path", "old_string", "new_string"],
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
