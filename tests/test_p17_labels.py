from test_p17_brain import cert, memory, spec

from qurie.brain import recall

__all__ = ["memory"]

TESTS = [
    {"at": 0.3, "held": 12, "of": 64, "stopped": 44, "missed": 8, "peak_c": 61.0, "stop_minutes": 41.0},
    {"at": 0.4, "held": 13, "of": 64, "stopped": 43, "missed": 8, "peak_c": 61.0, "stop_minutes": 40.0},
    {"at": 0.6, "held": 13, "of": 64, "stopped": 42, "missed": 9, "peak_c": 61.0, "stop_minutes": 40.0},
]
GATE = {"held": 912, "of": 1000, "stopped": 81, "missed": 7, "peak_c": 61.0, "hottest_room_c": 32.0}


def found(memory, gate=None):
    brain = memory[0]
    return recall.bundle(brain, "robots/sim-arm", spec(300, 6, 60), "jobs/2026-12-06-bbbb", cert=cert(), tests=TESTS, gate=gate)


def test_every_line_of_evidence_has_a_label_a_person_can_read(memory):
    lines = found(memory, GATE)
    labels = [line.label for line in lines]
    assert labels[0] == "The task: 300 g, 6 a minute, 60 min"
    assert "Shoulder lift heat calibration, 4.1 K/W" in labels
    assert "Elbow flex heat calibration, 3.2 K/W" in labels
    assert ["Small test at 30%", "Small test at 40%", "Small test at 60%"] == [line.label for line in lines if line.at is not None]
    assert "1,000-world check, 81 stopped by heat" in labels
    assert "Dec 4, held 998 of 1,000 sim worlds" in labels
    assert "Dec 4, did not hold, 900 of 1,000 sim worlds" in labels
    assert not any(folder in label for label in labels for folder in ("jobs/", "joints/", "fixes/", "robots/"))


def test_cited_small_tests_fold_into_one_source_and_numbers_follow_first_use(memory):
    lines = found(memory)
    by_label = {line.label: line.id for line in lines}
    shoulder = by_label["Shoulder lift heat calibration, 4.1 K/W"]
    tests = [line.id for line in lines if line.at is not None]
    held = by_label["Dec 4, held 998 of 1,000 sim worlds"]
    labels, cites = recall.numbered(lines, [[tests[0], shoulder, tests[2]], [held, shoulder]])
    assert labels == ["Small tests at 30–60%", "Shoulder lift heat calibration, 4.1 K/W", "Dec 4, held 998 of 1,000 sim worlds"]
    assert cites == [[1, 2], [2, 3]]


def test_one_cited_small_test_keeps_its_own_label(memory):
    lines = found(memory)
    test = next(line.id for line in lines if line.at == 0.4)
    labels, cites = recall.numbered(lines, [[test]])
    assert labels == ["Small test at 40%"]
    assert cites == [[1]]
