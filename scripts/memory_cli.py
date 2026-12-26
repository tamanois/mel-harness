"""Manual browser for the durable global memory.

Usage (from the repository root):
    .venv/bin/python scripts/memory_cli.py list [--kind KIND] [--limit N] [--json]
    .venv/bin/python scripts/memory_cli.py get ID [--json]
    .venv/bin/python scripts/memory_cli.py recall QUERY [--k N] [--max-chars N] [--json]
    .venv/bin/python scripts/memory_cli.py add CONTENT [--kind KIND] [--json]
    .venv/bin/python scripts/memory_cli.py update ID CONTENT [--kind KIND] [--json]
    .venv/bin/python scripts/memory_cli.py delete ID [--json]

``add`` and ``update`` accept ``-`` as CONTENT to read the text from stdin.
The script reads settings from ``.env`` / the environment exactly like the agent
(``LLM_AGENT_DIR``, ``LLM_AGENT_GLOBAL_MEMORY_DIR``, embedding settings), so set
``LLM_AGENT_DIR`` to inspect another store. Task working notes are separate and
append-only; they live under ``tasks/<id>/runtime/memory/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.global_memory import DEFAULT_KIND, GlobalMemory  # noqa: E402
from core.config import Settings  # noqa: E402

PREVIEW_CHARS = 100


def _store() -> GlobalMemory:
    """Open the global memory configured by the environment / .env."""
    return GlobalMemory.from_settings(Settings(_cli_parse_args=[], _env_file=None))


def _content(value: str) -> str:
    """Positional content, or stdin when the value is ``-``."""
    if value == "-":
        return sys.stdin.read()
    return value


def _preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    single = " ".join((text or "").split())
    if len(single) <= limit:
        return single
    return single[: limit - 1].rstrip() + "…"


def _stamp(record: dict[str, Any]) -> str:
    return str(record.get("updated_ts") or record.get("ts") or "-")


def _print_record(record: dict[str, Any], *, similarity: bool = False) -> None:
    parts = [str(record["id"]), f"[{record['kind']}]"]
    stamp = _stamp(record)
    if stamp != "-":
        parts.append(stamp)
    if similarity and record.get("similarity") is not None:
        parts.append(f"similarity={record['similarity']}")
    print("  ".join(parts))
    source_task = record.get("source_task_id")
    if source_task:
        source_run = record.get("source_run_id") or "-"
        print(f"  source: task={source_task} run={source_run}")
    print(f"  {record.get('content', '')}")


def _emit_json(data: Any) -> int:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_list(args: argparse.Namespace, store: GlobalMemory) -> int:
    records = store.list_records(kind=args.kind)
    total = len(records)
    if args.limit > 0:
        records = records[: args.limit]
    if args.json:
        return _emit_json({"total": total, "records": records})
    if not records:
        print("(no global memory records)")
        return 0
    for record in records:
        print(
            f"{record['id']}  {record['kind']:<12}  {_stamp(record)}  "
            f"{_preview(record['content'])}"
        )
    shown = len(records)
    suffix = f" (showing {shown} of {total})" if shown != total else ""
    print(f"\n{total} record(s){suffix}")
    return 0


def cmd_get(args: argparse.Namespace, store: GlobalMemory) -> int:
    record = store.get_record(args.record_id)
    if record is None:
        print(f"error: no global memory record with id {args.record_id!r}", file=sys.stderr)
        return 1
    if args.json:
        return _emit_json(record)
    _print_record(record)
    return 0


def cmd_recall(args: argparse.Namespace, store: GlobalMemory) -> int:
    result = store.recall(args.query, k=args.k, max_chars=args.max_chars)
    if args.json:
        return _emit_json(result)
    if not result["results"]:
        print("(no matching global memory records)")
        return 0
    for item in result["results"]:
        _print_record(item, similarity=True)
    if result.get("truncated"):
        print("\n(results truncated to the recall character budget)")
    return 0


def cmd_add(args: argparse.Namespace, store: GlobalMemory) -> int:
    result = store.save(_content(args.content), kind=args.kind or DEFAULT_KIND)
    if args.json:
        return _emit_json(result)
    verb = "updated near-duplicate" if result["updated"] else "saved"
    print(f"{verb} {result['id']} [{result['kind']}]")
    return 0


def cmd_update(args: argparse.Namespace, store: GlobalMemory) -> int:
    result = store.update(args.record_id, _content(args.content), kind=args.kind)
    if args.json:
        return _emit_json(result)
    print(f"updated {result['id']} [{result['kind']}]")
    return 0


def cmd_delete(args: argparse.Namespace, store: GlobalMemory) -> int:
    result = store.forget(args.record_id)
    if args.json:
        return _emit_json(result)
    print(f"deleted {result['id']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memory_cli.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="list stored records")
    list_parser.add_argument("--kind", default="", help="only show this kind")
    list_parser.add_argument("--limit", type=int, default=0, help="show at most N records")
    list_parser.add_argument("--json", action="store_true", help="machine-readable output")
    list_parser.set_defaults(handler=cmd_list)

    get_parser = sub.add_parser("get", help="show one record by id")
    get_parser.add_argument("record_id", metavar="ID")
    get_parser.add_argument("--json", action="store_true", help="machine-readable output")
    get_parser.set_defaults(handler=cmd_get)

    recall_parser = sub.add_parser("recall", help="semantic search (uses the embedder)")
    recall_parser.add_argument("query")
    recall_parser.add_argument("--k", type=int, default=None, help="maximum results")
    recall_parser.add_argument(
        "--max-chars", type=int, default=None, help="character budget"
    )
    recall_parser.add_argument("--json", action="store_true", help="machine-readable output")
    recall_parser.set_defaults(handler=cmd_recall)

    add_parser = sub.add_parser("add", help="save a new record (dedupes near-duplicates)")
    add_parser.add_argument("content", help="record text, or '-' to read stdin")
    add_parser.add_argument("--kind", default="", help="category (default: note)")
    add_parser.add_argument("--json", action="store_true", help="machine-readable output")
    add_parser.set_defaults(handler=cmd_add)

    update_parser = sub.add_parser("update", help="replace an existing record's content")
    update_parser.add_argument("record_id", metavar="ID")
    update_parser.add_argument("content", help="new text, or '-' to read stdin")
    update_parser.add_argument(
        "--kind", default="", help="new category (keeps the current one when empty)"
    )
    update_parser.add_argument("--json", action="store_true", help="machine-readable output")
    update_parser.set_defaults(handler=cmd_update)

    delete_parser = sub.add_parser("delete", help="delete a record by id")
    delete_parser.add_argument("record_id", metavar="ID")
    delete_parser.add_argument("--json", action="store_true", help="machine-readable output")
    delete_parser.set_defaults(handler=cmd_delete)
    return parser


def main(argv: Sequence[str] | None = None, *, store: GlobalMemory | None = None) -> int:
    """Dispatch one command; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        active = store if store is not None else _store()
        return int(args.handler(args, active))
    except Exception as exc:  # noqa: BLE001 - a manual browser should print, not trace
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
