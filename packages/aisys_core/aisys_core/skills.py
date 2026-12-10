"""Skill registry. Each skill is a folder containing SKILL.md:

    ---
    name: extract-invoice
    description: Extract totals and line items from invoice text
    ---
    Instructions the agent follows...
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    path: str


def parse_skill(text: str, path: str = "") -> Skill:
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing frontmatter")
    parts = text.split("---", 2)
    if len(parts) != 3:
        raise ValueError(f"{path}: unterminated frontmatter")
    _, fm, body = parts
    meta: dict[str, str] = {}
    for line in fm.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    if "name" not in meta or "description" not in meta:
        raise ValueError(f"{path}: 'name' and 'description' are required")
    return Skill(meta["name"], meta["description"], body.strip(), path)


class SkillRegistry:
    def __init__(self, root: str | Path) -> None:
        self._skills: dict[str, Skill] = {}
        for f in sorted(Path(root).glob("*/SKILL.md")):
            skill = parse_skill(f.read_text(encoding="utf-8"), str(f))
            if skill.name in self._skills:
                raise ValueError(f"duplicate skill name: {skill.name}")
            self._skills[skill.name] = skill

    def get(self, name: str) -> Skill:
        if name not in self._skills:
            raise KeyError(name)
        return self._skills[name]

    def names(self) -> list[str]:
        return sorted(self._skills)

    def match(self, text: str) -> list[Skill]:
        """Keyword match on descriptions, best first. Deterministic, no model call."""
        words = {w.lower() for w in re.findall(r"[a-zA-Z]+", text)}
        scored: list[tuple[int, Skill]] = []
        for s in self._skills.values():
            kw = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", s.description)}
            overlap = len(words & kw)
            if overlap:
                scored.append((overlap, s))
        return [s for _, s in sorted(scored, key=lambda x: -x[0])]
