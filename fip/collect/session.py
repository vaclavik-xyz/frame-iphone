"""Pure step machine for a guided collection session.

Drives the phone page and headset panel through ready -> countdown -> recording -> review -> done,
writing out_dir/session.json after every state change so takes are never silently lost.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Protocol

from .scenario import Scenario, Step


class ActionRefused(Exception):
    """Raised when an action is not permitted in the current session phase."""


@dataclass
class RecordResult:
    """Outcome of a single recording attempt."""

    ok: bool
    sets: int | None
    message: str
    take: str | None


class Recorder(Protocol):
    """Non-blocking recorder interface driven by Session.tick()."""

    def start(self, name: str, seconds: float, note: str) -> None: ...

    def poll(self) -> RecordResult | None: ...


class Session:
    """State machine walking a Scenario and persisting its takes to session.json."""

    def __init__(
        self,
        scenario: Scenario,
        recorder: Recorder,
        out_dir: str,
        clock: Callable[[], float] = time.monotonic,
        countdown_s: float = 3.0,
        session_id: str | None = None,
    ):
        self.scenario = scenario
        self.recorder = recorder
        self.out_dir = out_dir
        self._clock = clock
        self._countdown_s = float(countdown_s)
        self.session_id = session_id or f"{time.strftime('%Y%m%d-%H%M')}-{scenario.name}"

        self._started_iso = datetime.now().astimezone().isoformat(timespec='seconds')
        self._ended_iso: str | None = None
        self._phase = 'ready'
        self._step_index = 0
        self._countdown_end: float | None = None
        self._rec_end: float | None = None
        self._rec_name: str | None = None
        self._rec_started_wall: float | None = None
        self._review: RecordResult | None = None
        self._takes: list[list[dict[str, Any]]] = [[] for _ in scenario.steps]

        os.makedirs(self.out_dir, exist_ok=True)
        self._save()

    @property
    def _current_step(self) -> Step | None:
        if 0 <= self._step_index < len(self.scenario.steps):
            return self.scenario.steps[self._step_index]
        return None

    def state(self) -> dict[str, Any]:
        """Current session state matching the GET /state contract (without server_time)."""
        now = self._clock()
        countdown = (
            max(0.0, self._countdown_end - now)
            if self._phase == 'countdown' and self._countdown_end is not None
            else None
        )
        seconds_left = (
            max(0.0, self._rec_end - now)
            if self._phase == 'recording' and self._rec_end is not None
            else None
        )
        review = (
            {
                'ok': self._review.ok,
                'sets': self._review.sets,
                'message': self._review.message,
                'take': self._review.take,
            }
            if self._phase == 'review' and self._review is not None
            else None
        )
        step = None if self._phase == 'done' else self._current_step
        return {
            'session': self.session_id,
            'scenario': self.scenario.name,
            'step_index': self._step_index,
            'steps_total': len(self.scenario.steps),
            'step': step.to_dict() if step is not None else None,
            'phase': self._phase,
            'countdown': countdown,
            'seconds_left': seconds_left,
            'review': review,
        }

    def action(self, name: str) -> dict[str, Any]:
        """Apply a user action ('start', 'next', 'repeat', 'end') or raise ActionRefused."""
        if name not in ('start', 'next', 'repeat', 'end'):
            raise ActionRefused(f'unknown action {name!r}')

        if self._phase == 'ready':
            step = self._current_step
            assert step is not None
            if name == 'end':
                self._finish()
            elif step.record and name == 'start':
                self._phase = 'countdown'
                self._countdown_end = self._clock() + self._countdown_s
                self._save()
            elif not step.record and name == 'next':
                self._advance_step()
            else:
                raise ActionRefused(f'action {name!r} not allowed in ready (record={step.record})')
            return self.state()

        if self._phase == 'review':
            if name == 'next':
                self._review = None
                self._advance_step()
            elif name == 'repeat':
                if self._takes[self._step_index]:
                    self._takes[self._step_index][-1]['discarded'] = True
                self._review = None
                self._phase = 'ready'
                self._save()
            elif name == 'end':
                self._review = None
                self._finish()
            else:
                raise ActionRefused(f'action {name!r} not allowed in review')
            return self.state()

        raise ActionRefused(f'action {name!r} not allowed in phase {self._phase!r}')

    def tick(self) -> None:
        """Advance time-driven transitions (countdown -> recording -> review)."""
        now = self._clock()
        if self._phase == 'countdown' and self._countdown_end is not None:
            if now >= self._countdown_end:
                step = self._current_step
                assert step is not None
                take_name = f'{self.session_id}-{step.id}'
                self._countdown_end = None
                self._rec_name = take_name
                self._rec_started_wall = time.time()
                self._rec_end = now + float(step.seconds)
                try:
                    self.recorder.start(take_name, float(step.seconds), step.instruction)
                except Exception as exc:
                    self._record_finished(
                        RecordResult(ok=False, sets=None, message=str(exc), take=None),
                    )
                    return
                self._phase = 'recording'
                self._save()
        elif self._phase == 'recording':
            res = self.recorder.poll()
            if res is not None:
                self._record_finished(res)

    def _record_finished(self, res: RecordResult) -> None:
        step = self._current_step
        assert step is not None
        self._takes[self._step_index].append({
            'name': self._rec_name or f'{self.session_id}-{step.id}',
            'take': res.take,
            'ok': bool(res.ok),
            'sets': res.sets,
            'message': res.message,
            'discarded': False,
            'role': step.role,
            'labels': step.labels,
            'started': self._rec_started_wall,
            'ended': time.time(),
        })
        self._rec_end = None
        self._rec_name = None
        self._rec_started_wall = None
        self._review = res
        self._phase = 'review'
        self._save()

    def _advance_step(self) -> None:
        self._step_index += 1
        if self._step_index >= len(self.scenario.steps):
            self._finish()
        else:
            self._phase = 'ready'
            self._save()

    def _finish(self) -> None:
        self._phase = 'done'
        self._countdown_end = None
        self._rec_end = None
        if self._ended_iso is None:
            self._ended_iso = datetime.now().astimezone().isoformat(timespec='seconds')
        self._save()

    def _save(self) -> None:
        payload = {
            'session': self.session_id,
            'scenario': self.scenario.name,
            'started': self._started_iso,
            'ended': self._ended_iso,
            'phase': self._phase,
            'steps': [
                {**step.to_dict(), 'takes': self._takes[i]}
                for i, step in enumerate(self.scenario.steps)
            ],
        }
        path = os.path.join(self.out_dir, 'session.json')
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write('\n')
        os.replace(tmp, path)
