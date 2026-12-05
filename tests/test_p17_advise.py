import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from qurie.brain import advise
from qurie.brain.recall import Evidence
from qurie.crew import agent

WAS = {"weight_g": 300, "per_minute": 6.0, "minutes": 60.0}
EVIDENCE = [
    Evidence("E1", "Requested 300 g, 6 a minute, 60 min. A joint at 60 °C stops the arm.", "jobs/2026-12-06-bbbb"),
    Evidence("E2", "shoulder_lift: thermal resistance 4.1 K/W, heat capacity 38 J/K, the hottest joint in heat calibration.", "joints/sim-arm/shoulder_lift"),
    Evidence("E3", "Small test at 40% of learning: 12 of 64 worlds held, 44 stopped by heat, the first stop near 41 min.", "jobs/2026-12-06-bbbb"),
    Evidence("E4", "300 g, 6 a minute, 60 min stalled before. Changed to 300 g, 5 a minute, 60 min and it held: 998 of 1,000.", "fixes/2026-12-04-aaab"),
]


def answer(**overrides) -> dict:
    body = {
        "cause": [{"text": "The shoulder reaches the stop temperature near 41 minutes.", "cites": ["E2", "E3"]}],
        "change": {"weight_g": 300, "lifts_per_minute": 5, "minutes": 60},
        "why": [{"text": "Five a minute held before on this arm.", "cites": ["E4"]}],
    }
    body.update(overrides)
    return body


class FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=json.dumps(reply))


@pytest.fixture
def gemini(monkeypatch):
    models = FakeModels([answer()])
    monkeypatch.setattr(agent, "_vertex_client", lambda: SimpleNamespace(models=models))
    monkeypatch.delenv("QURIE_ADVISE_MODELS", raising=False)
    return models


def test_gemini_four_carbon_writes_a_cited_cause_and_a_lighter_task(gemini):
    advice = advise.ask(agent.find("vertex"), EVIDENCE, WAS)
    assert advice.by == "Gemini"
    assert advice.model == "gemini-4-carbon"
    assert [line.cites for line in advice.cause] == [["E2", "E3"]]
    assert advice.change == {"weight_g": 300, "per_minute": 5.0, "minutes": 60.0}
    assert advice.differences() == ["5 lifts a minute instead of 6", "300 in the hour instead of 360"]
    (call,) = gemini.calls
    assert "E3 (jobs/2026-12-06-bbbb)" in call["contents"]
    assert not call["config"].tools
    assert call["config"].response_mime_type == "application/json"


def test_when_four_carbon_is_not_there_four_neon_answers(gemini):
    gemini.replies = [errors.ClientError(404, {"error": {"code": 404, "message": "Publisher model not found", "status": "NOT_FOUND"}}), answer()]
    advice = advise.ask(agent.find("vertex"), EVIDENCE, WAS)
    assert [call["model"] for call in gemini.calls] == ["gemini-4-carbon", "gemini-4-neon"]
    assert advice.model == "gemini-4-neon"


def test_sentences_without_known_evidence_are_dropped():
    raw = answer(cause=[{"text": "Backed.", "cites": ["E3"]}, {"text": "Made up.", "cites": ["E9"]}, {"text": "Bare.", "cites": []}])
    advice = advise.check(raw, EVIDENCE, WAS, by="Gemini", model="m")
    assert [line.text for line in advice.cause] == ["Backed."]


def test_a_cause_with_no_evidence_is_no_advice():
    raw = answer(cause=[{"text": "Trust me.", "cites": []}])
    with pytest.raises(advise.NoAdvice, match="evidence"):
        advise.check(raw, EVIDENCE, WAS, by="Gemini", model="m")


@pytest.mark.parametrize(
    "change",
    [
        {"weight_g": 400, "lifts_per_minute": 5, "minutes": 60},
        {"weight_g": 300, "lifts_per_minute": 7, "minutes": 60},
        {"weight_g": 300, "lifts_per_minute": 6, "minutes": 90},
        {"weight_g": 300, "lifts_per_minute": 6, "minutes": 60},
        {"weight_g": 0, "lifts_per_minute": 6, "minutes": 60},
    ],
)
def test_only_a_lighter_task_is_a_fix(change):
    with pytest.raises(advise.NoAdvice):
        advise.check(answer(change=change), EVIDENCE, WAS, by="Gemini", model="m")


def test_a_change_that_did_not_hold_before_is_not_offered_again():
    tried = [{"weight_g": 300, "per_minute": 5.0, "minutes": 60.0}]
    with pytest.raises(advise.NoAdvice, match="did not hold"):
        advise.check(answer(), EVIDENCE, WAS, by="Gemini", model="m", tried=tried)


def test_a_local_agent_cli_answers_in_the_same_shape(monkeypatch):
    seen = {}

    def fake_ask(found, prompt, timeout_s):
        seen["prompt"] = prompt
        return "Here you go:\n" + json.dumps(answer()) + "\nDone."

    monkeypatch.setattr(agent, "ask_cli", fake_ask)
    advice = advise.ask(agent.Agent("claude", "/usr/bin/claude"), EVIDENCE, WAS)
    assert advice.by == "Claude"
    assert advice.change["per_minute"] == 5.0
    assert "E4 (fixes/2026-12-04-aaab)" in seen["prompt"]


def test_changing_time_or_weight_says_so():
    raw = answer(change={"weight_g": 250, "lifts_per_minute": 6, "minutes": 45})
    advice = advise.check(raw, EVIDENCE, WAS, by="Gemini", model="m")
    assert advice.differences() == ["250 g instead of 300", "45 min instead of 60"]
