"""Scenario schema and loader for guided data-collection sessions.

A scenario is a small JSON file describing the ordered steps a wearer records on the Frame
with the iPhone as input and screen content (docs/superpowers/specs/2026-12-13-collect-design.md).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

VALID_PHONES = ('white', 'flash', 'flash-dark', 'free', 'none')
VALID_LABELS = ('flash', 'tracker', 'none')
VALID_ROLES = ('train', 'bench', 'negative')


@dataclass
class Step:
    """One step in a collection scenario."""

    id: str
    instruction: str
    phone: str
    seconds: int | float
    record: bool = True
    labels: str = 'none'
    role: str = 'train'

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'instruction': self.instruction,
            'phone': self.phone,
            'seconds': self.seconds,
            'record': self.record,
            'labels': self.labels,
            'role': self.role,
        }


@dataclass
class Scenario:
    """An ordered list of steps forming one collection session."""

    name: str
    steps: list[Step]


def _default_labels(phone: str, record: bool) -> str:
    if not record:
        return 'none'
    if phone in ('flash', 'flash-dark'):
        return 'flash'
    if phone == 'free':
        return 'tracker'
    return 'none'


def _default_role(phone: str, record: bool) -> str:
    if phone == 'free':
        return 'bench'
    if phone == 'none' and record:
        return 'negative'
    return 'train'


def parse_scenario(data: Any) -> Scenario:
    """Validate and convert decoded JSON into a Scenario; ValueError names any bad field."""
    if not isinstance(data, dict):
        raise ValueError('scenario must be a JSON object')

    name = data.get('name')
    if not isinstance(name, str) or not name.strip():
        raise ValueError('scenario: missing or empty name')

    raw_steps = data.get('steps')
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError('scenario: steps must be a non-empty list')

    steps: list[Step] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            raise ValueError(f'step {idx}: step must be an object')

        step_id = raw.get('id')
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError(f'step {idx}: missing or empty id')
        if step_id in seen_ids:
            raise ValueError(f'step {idx}: duplicate id {step_id!r}')
        seen_ids.add(step_id)

        instruction = raw.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f'step {idx} ({step_id}): missing or empty instruction')

        record = raw.get('record', True)
        if not isinstance(record, bool):
            raise ValueError(f'step {idx} ({step_id}): record must be a boolean')

        if 'phone' in raw:
            phone = raw['phone']
        elif not record:
            phone = 'none'
        else:
            raise ValueError(f'step {idx} ({step_id}): missing phone')
        if not isinstance(phone, str) or phone not in VALID_PHONES:
            raise ValueError(f'step {idx} ({step_id}): invalid phone {phone!r}')

        if 'seconds' in raw:
            seconds = raw['seconds']
        elif not record:
            seconds = 0
        else:
            raise ValueError(f'step {idx} ({step_id}): missing seconds')
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ValueError(f'step {idx} ({step_id}): seconds must be a number')
        if record and seconds <= 0:
            raise ValueError(f'step {idx} ({step_id}): seconds must be positive for a recording step')
        if not record and seconds < 0:
            raise ValueError(f'step {idx} ({step_id}): seconds must be non-negative')

        labels = raw['labels'] if 'labels' in raw else _default_labels(phone, record)
        if not isinstance(labels, str) or labels not in VALID_LABELS:
            raise ValueError(f'step {idx} ({step_id}): invalid labels {labels!r}')

        role = raw['role'] if 'role' in raw else _default_role(phone, record)
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise ValueError(f'step {idx} ({step_id}): invalid role {role!r}')

        steps.append(Step(
            id=step_id,
            instruction=instruction,
            phone=phone,
            seconds=seconds,
            record=record,
            labels=labels,
            role=role,
        ))

    return Scenario(name=name, steps=steps)


def load_scenario(path: str | os.PathLike[str]) -> Scenario:
    """Load and validate a scenario JSON file."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return parse_scenario(data)
