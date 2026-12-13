from __future__ import annotations

import json
from pathlib import Path

import pytest

from fip.collect.scenario import Scenario, Step, load_scenario
from fip.collect.session import ActionRefused, RecordResult, Session

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_SCENARIO = REPO_ROOT / 'frame' / 'collect' / 'scenarios' / 'base.json'


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class FakeRecorder:
    """Completes each take after ``ticks_to_finish`` poll() calls."""

    def __init__(self, results: list[RecordResult] | None = None, ticks_to_finish: int = 2):
        self.results = list(results) if results is not None else []
        self.ticks_to_finish = ticks_to_finish
        self.calls: list[tuple[str, float, str]] = []
        self._polls = 0
        self._running = False
        self._active_result: RecordResult | None = None

    def start(self, name: str, seconds: float, note: str) -> None:
        assert not self._running, 'recorder already running'
        self.calls.append((name, seconds, note))
        self._running = True
        self._polls = 0
        if self.results:
            self._active_result = self.results.pop(0)
        else:
            self._active_result = RecordResult(
                ok=True, sets=120, message='ok', take=f'/tmp/rec/{name}',
            )

    def poll(self) -> RecordResult | None:
        if not self._running:
            return None
        self._polls += 1
        if self._polls < self.ticks_to_finish:
            return None
        self._running = False
        res = self._active_result
        self._active_result = None
        return res


def _two_step_scenario() -> Scenario:
    return Scenario(
        name='demo',
        steps=[
            Step(
                id='s1',
                instruction='První krok',
                phone='flash',
                seconds=10,
                record=True,
                labels='flash',
                role='train',
            ),
            Step(
                id='s2',
                instruction='Druhý krok',
                phone='free',
                seconds=15,
                record=True,
                labels='tracker',
                role='bench',
            ),
        ],
    )


def test_load_base_scenario():
    sc = load_scenario(BASE_SCENARIO)
    assert sc.name == 'base'
    assert len(sc.steps) == 6
    assert all(step.instruction.strip() for step in sc.steps)
    total_seconds = sum(step.seconds for step in sc.steps)
    assert 240 <= total_seconds <= 360
    roles = {step.role for step in sc.steps}
    assert {'train', 'bench', 'negative'} <= roles


def test_scenario_defaults(tmp_path):
    path = tmp_path / 'defaults.json'
    path.write_text(json.dumps({
        'name': 'defaults',
        'steps': [
            {'id': 'a', 'instruction': 'A', 'phone': 'flash', 'seconds': 20},
            {'id': 'b', 'instruction': 'B', 'phone': 'flash-dark', 'seconds': 20},
            {'id': 'c', 'instruction': 'C', 'phone': 'free', 'seconds': 20},
            {'id': 'd', 'instruction': 'D', 'phone': 'none', 'seconds': 20},
            {'id': 'e', 'instruction': 'E', 'phone': 'white', 'seconds': 20},
            {'id': 'f', 'instruction': 'F', 'phone': 'none', 'record': False},
        ],
    }), encoding='utf-8')
    sc = load_scenario(path)
    by_id = {s.id: s for s in sc.steps}
    assert (by_id['a'].record, by_id['a'].labels, by_id['a'].role) == (True, 'flash', 'train')
    assert (by_id['b'].record, by_id['b'].labels, by_id['b'].role) == (True, 'flash', 'train')
    assert (by_id['c'].record, by_id['c'].labels, by_id['c'].role) == (True, 'tracker', 'bench')
    assert (by_id['d'].record, by_id['d'].labels, by_id['d'].role) == (True, 'none', 'negative')
    assert (by_id['e'].record, by_id['e'].labels, by_id['e'].role) == (True, 'none', 'train')
    assert (by_id['f'].record, by_id['f'].labels, by_id['f'].seconds) == (False, 'none', 0)


def test_bad_scenario_names_the_field(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps({
        'name': 'bad',
        'steps': [
            {'id': 's1', 'instruction': 'Krok', 'phone': 'purple', 'seconds': 10},
        ],
    }), encoding='utf-8')
    with pytest.raises(ValueError, match='phone'):
        load_scenario(path)


def test_walks_ready_countdown_recording_review(tmp_path):
    clock = FakeClock(1000.0)
    rec = FakeRecorder(ticks_to_finish=2)
    sess = Session(_two_step_scenario(), rec, str(tmp_path), clock=clock, countdown_s=3.0)

    st = sess.state()
    assert st['phase'] == 'ready'
    assert st['step_index'] == 0
    assert st['steps_total'] == 2
    assert st['step']['id'] == 's1'
    assert st['countdown'] is None
    assert st['seconds_left'] is None
    assert st['review'] is None
    assert 'server_time' not in st

    st = sess.action('start')
    assert st['phase'] == 'countdown'
    assert st['countdown'] == pytest.approx(3.0)

    clock.advance(1.5)
    sess.tick()
    assert sess.state()['phase'] == 'countdown'
    assert sess.state()['countdown'] == pytest.approx(1.5)
    assert rec.calls == []

    clock.advance(1.5)
    sess.tick()
    st = sess.state()
    assert st['phase'] == 'recording'
    assert st['countdown'] is None
    assert st['seconds_left'] == pytest.approx(10.0)
    assert len(rec.calls) == 1
    assert rec.calls[0][0] == f"{st['session']}-s1"
    assert rec.calls[0][1] == 10

    clock.advance(4.0)
    sess.tick()
    assert sess.state()['phase'] == 'recording'
    assert sess.state()['seconds_left'] == pytest.approx(6.0)

    clock.advance(6.0)
    sess.tick()
    st = sess.state()
    assert st['phase'] == 'review'
    assert st['seconds_left'] is None
    assert st['review'] == {
        'ok': True,
        'sets': 120,
        'message': 'ok',
        'take': f"/tmp/rec/{st['session']}-s1",
    }

    st = sess.action('next')
    assert st['phase'] == 'ready'
    assert st['step_index'] == 1
    assert st['step']['id'] == 's2'
    assert st['review'] is None


def test_failed_recording_goes_to_review_not_ok(tmp_path):
    clock = FakeClock(10.0)
    rec = FakeRecorder(
        results=[RecordResult(ok=False, sets=None, message='no end after 25 s', take='/tmp/rec/bad')],
        ticks_to_finish=1,
    )
    sess = Session(_two_step_scenario(), rec, str(tmp_path), clock=clock, countdown_s=3.0)

    sess.action('start')
    clock.advance(3.0)
    sess.tick()
    assert sess.state()['phase'] == 'recording'

    sess.tick()
    st = sess.state()
    assert st['phase'] == 'review'
    assert st['step_index'] == 0
    assert st['review'] == {
        'ok': False,
        'sets': None,
        'message': 'no end after 25 s',
        'take': '/tmp/rec/bad',
    }


def test_repeat_discards_and_reruns(tmp_path):
    clock = FakeClock(50.0)
    rec = FakeRecorder(
        results=[
            RecordResult(ok=True, sets=80, message='first', take='/tmp/rec/take1'),
            RecordResult(ok=True, sets=195, message='second', take='/tmp/rec/take2'),
        ],
        ticks_to_finish=1,
    )
    sess = Session(_two_step_scenario(), rec, str(tmp_path), clock=clock, countdown_s=3.0)

    sess.action('start')
    clock.advance(3.0)
    sess.tick()
    sess.tick()
    assert sess.state()['phase'] == 'review'

    st = sess.action('repeat')
    assert st['phase'] == 'ready'
    assert st['step_index'] == 0
    assert st['review'] is None

    sess.action('start')
    clock.advance(3.0)
    sess.tick()
    sess.tick()
    assert sess.state()['phase'] == 'review'
    assert sess.state()['review']['take'] == '/tmp/rec/take2'

    data = json.loads((tmp_path / 'session.json').read_text(encoding='utf-8'))
    takes = data['steps'][0]['takes']
    assert len(takes) == 2
    assert takes[0]['take'] == '/tmp/rec/take1'
    assert takes[0]['discarded'] is True
    assert takes[1]['take'] == '/tmp/rec/take2'
    assert takes[1]['discarded'] is False


def test_wrong_phase_action_refused(tmp_path):
    clock = FakeClock(0.0)
    rec = FakeRecorder(ticks_to_finish=2)
    sess = Session(_two_step_scenario(), rec, str(tmp_path), clock=clock, countdown_s=3.0)

    # In ready (recording step): next and repeat refused
    with pytest.raises(ActionRefused):
        sess.action('next')
    with pytest.raises(ActionRefused):
        sess.action('repeat')

    # In countdown: start, next, repeat refused
    sess.action('start')
    for act in ('start', 'next', 'repeat'):
        with pytest.raises(ActionRefused):
            sess.action(act)

    # In recording: start, next, repeat, end refused (and not queued)
    clock.advance(3.0)
    sess.tick()
    assert sess.state()['phase'] == 'recording'
    for act in ('start', 'next', 'repeat', 'end'):
        with pytest.raises(ActionRefused):
            sess.action(act)

    # Finish recording -> review; start refused
    sess.tick()
    sess.tick()
    assert sess.state()['phase'] == 'review'
    with pytest.raises(ActionRefused):
        sess.action('start')

    # End -> done; everything refused
    sess.action('end')
    assert sess.state()['phase'] == 'done'
    for act in ('start', 'next', 'repeat', 'end'):
        with pytest.raises(ActionRefused):
            sess.action(act)


def test_non_recording_step_needs_only_next(tmp_path):
    sc = Scenario(
        name='intro',
        steps=[
            Step(
                id='prep',
                instruction='Připrav si telefon',
                phone='none',
                seconds=0,
                record=False,
                labels='none',
                role='train',
            ),
            Step(
                id='s1',
                instruction='Nahrávej',
                phone='flash',
                seconds=10,
                record=True,
                labels='flash',
                role='train',
            ),
        ],
    )
    rec = FakeRecorder()
    sess = Session(sc, rec, str(tmp_path), clock=FakeClock())
    assert sess.state()['phase'] == 'ready'
    assert sess.state()['step']['id'] == 'prep'

    with pytest.raises(ActionRefused):
        sess.action('start')

    st = sess.action('next')
    assert st['phase'] == 'ready'
    assert st['step_index'] == 1
    assert st['step']['id'] == 's1'
    assert rec.calls == []


def test_end_finishes_and_writes_session_json(tmp_path):
    clock = FakeClock(20.0)
    rec = FakeRecorder(ticks_to_finish=1)
    sess = Session(_two_step_scenario(), rec, str(tmp_path), clock=clock, countdown_s=3.0)

    sess.action('start')
    clock.advance(3.0)
    sess.tick()
    sess.tick()
    st = sess.action('end')
    assert st['phase'] == 'done'

    session_file = tmp_path / 'session.json'
    assert session_file.exists()
    data = json.loads(session_file.read_text(encoding='utf-8'))
    assert data['scenario'] == 'demo'
    assert data['session'] == st['session']
    assert data['phase'] == 'done'
    assert data['started']
    assert data['ended']
    takes = data['steps'][0]['takes']
    assert len(takes) == 1
    for key in ('name', 'take', 'ok', 'sets', 'message', 'discarded', 'role', 'labels', 'started', 'ended'):
        assert key in takes[0]
