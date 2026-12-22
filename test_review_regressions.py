import datetime
from backend.elevator_env import ElevatorEnvironment
from backend.predictive_positioner import PredictivePositioner

def test_capacity_and_distinct_predictions():
    env = ElevatorEnvironment(capacity=8)
    env.elevator_positions = [2, 4, 6]
    pos = PredictivePositioner()
    d = [15.] + [0.]*9
    def evaluate(token):
        return pos.evaluate(env, .8, d, set(), current_time=100, prediction_id=token)
    assert not evaluate(1)[0]
    assert not evaluate(1)[0]
    assert len(evaluate(2)[2]) == 2
    assert len(pos.assigned_elevators) == 2
    assert not evaluate(2)[2]

def test_evening_multiple_floors():
    env = ElevatorEnvironment(capacity=8)
    env.elevator_positions = [1, 2, 3]
    pos = PredictivePositioner(confirmation_cycles_required=1)
    d = [0.]*10
    d[9], d[7], d[5] = 9, 7, 4
    _, _, actions = pos.evaluate(env, .8, d, set())
    assert {a['target_floor'] for a in actions} == {10, 8, 6}

def test_stationed_capacity_and_emergency():
    env = ElevatorEnvironment(capacity=8)
    env.elevator_positions = [1, 4, 6]
    pos = PredictivePositioner(confirmation_cycles_required=1)
    _, _, actions = pos.evaluate(env, .8, [15.]+[0.]*9, {1})
    assert len(actions) == 1 and actions[0]['elevator_id'] == 2

def test_calendar_history_independent_of_queue():
    import pytest
    pytest.importorskip("flask")
    from backend import app
    dt = datetime.datetime(2026, 10, 14, 17, 30)
    app.seed_feature_buffer(dt, {'pending_requests':0})
    a = [x[:3] for x in app.FEATURE_BUFFER]
    app.seed_feature_buffer(dt, {'pending_requests':20})
    assert a == [x[:3] for x in app.FEATURE_BUFFER]
    assert a[0] == [17,21,2] and a[-1] == [17,30,2]
