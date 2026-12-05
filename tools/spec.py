"""The one shape every tool has: a schema, its handler, and its name.

Callers used to assemble tool lists and handler dicts by hand, repeating each tool
name in a second place that could drift away from the schema. A :class:`ToolSpec`
keeps the pair together and reads the name *from the schema*, so the two cannot
disagree; a :class:`ToolSet` is the value passed around instead of two parallel
structures, and :mod:`tools.policy` narrows it per agent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

Schema = dict[str, Any]


def _name_of(schema: Mapping[str, Any]) -> str:
    """The tool name declared by ``schema``, or ``ValueError`` when it declares none."""
    function = schema.get("function")
    name = function.get("name") if isinstance(function, Mapping) else None
    if not name:
        raise ValueError(
            "a tool schema must look like "
            "{'type': 'function', 'function': {'name': ..., 'parameters': ...}}"
        )
    return str(name)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One tool: the schema the model sees and the handler that answers it."""

    schema: Schema
    handler: Callable[..., Any]

    @classmethod
    def from_schema(cls, schema: Schema, handler: Callable[..., Any]) -> "ToolSpec":
        """Build a spec, rejecting a schema that declares no name."""
        _name_of(schema)
        return cls(schema=schema, handler=handler)

    @property
    def name(self) -> str:
        """The tool name, derived from the schema so the two cannot disagree."""
        return _name_of(self.schema)


@dataclass(frozen=True, slots=True)
class ToolSet:
    """An ordered collection of tools with unique names."""

    specs: tuple[ToolSpec, ...] = ()

    def __post_init__(self) -> None:
        names = [spec.name for spec in self.specs]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"a tool set may not declare the same tool twice: {duplicates}")

    @classmethod
    def of(cls, *specs: ToolSpec) -> "ToolSet":
        """A set of the given specs, in order."""
        return cls(specs=tuple(specs))

    def __len__(self) -> int:
        return len(self.specs)

    def __bool__(self) -> bool:
        return bool(self.specs)

    @property
    def names(self) -> tuple[str, ...]:
        """Tool names, in offering order."""
        return tuple(spec.name for spec in self.specs)

    @property
    def schemas(self) -> list[Schema]:
        """A fresh list, so a caller can extend it without mutating the set."""
        return [spec.schema for spec in self.specs]

    @property
    def handlers(self) -> dict[str, Callable[..., Any]]:
        """The handler map expected by ``LLMClient.complete(..., handlers=...)``."""
        return {spec.name: spec.handler for spec in self.specs}

    def merge(self, *others: "ToolSet") -> "ToolSet":
        """Concatenate sets; :meth:`__post_init__` refuses a duplicate name."""
        return ToolSet(specs=tuple(spec for source in (self, *others) for spec in source.specs))

    def map_handlers(self, replacements: Mapping[str, Callable[..., Any]]) -> "ToolSet":
        """A copy with the named handlers replaced; a name that is not present raises."""
        unknown = sorted(set(replacements) - set(self.names))
        if unknown:
            raise ValueError(f"no such tool to rewire: {unknown}")
        return ToolSet(
            specs=tuple(
                ToolSpec(schema=spec.schema, handler=replacements.get(spec.name, spec.handler))
                for spec in self.specs
            )
        )
