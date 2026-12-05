from test_p17_session import FakeCoach, flow, run

from qurie.server import session as module

__all__ = ["flow"]


def test_the_fix_names_its_sources_in_words_and_numbers_each_sentence(flow):
    made, _model, outcomes = flow
    FakeCoach.plans = ["pause"]
    outcomes.append(False)
    advice = run(made, "learn")["advice"]
    assert advice["labels"] == ["Shoulder lift heat calibration, 4.1 K/W", "Small test at 20%"]
    assert advice["cause"][0]["cites"] == [1, 2]
    assert advice["why"][0]["cites"] == [1]
    assert advice["tests"] == 4
    assert advice["checked"] is True


def test_a_failed_check_says_it_read_the_thousand_worlds(flow):
    made, _model, outcomes = flow
    FakeCoach.plans = ["pause", "finish"]
    outcomes.extend([False, False])
    run(made, "learn")
    advice = run(made, "try_fix")["advice"]
    assert advice["checked"] is True


def test_a_stall_ends_only_its_round_and_resume_keeps_going_without_a_fix(flow, monkeypatch):
    made, model, _ = flow
    monkeypatch.setattr(module, "ROUNDS", 2)
    FakeCoach.plans = ["pause", "stopped", "stopped"]
    first = run(made, "learn")
    assert first["advice"] is None and len(first["rounds"]["history"]) == 1
    assert first["learn"]["paused"] == "Stopped by you"
    state = run(made, "resume")
    assert state["advice"] is None
    assert state["learn"]["paused"] == "Stopped by you"
    assert model.evidence == []
