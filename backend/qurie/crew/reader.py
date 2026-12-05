import re

from qurie.arm.guard import CUT_MARGIN_C, stop_at
from qurie.sim.task import FASTEST_CYCLE_S, LIFT_M, Spec

NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "an": 1,
    "a": 1,
    "half an": 0.5,
}
NUMBER = r"(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|half an|an|a)"
STOP_MARGIN_C = CUT_MARGIN_C
CARRY = r"\b(?:carry|carries|carrying|forward and back|back and forth|forth and back)\b"
AS_OFTEN = r"\bas (?:many times|many|often|fast) as (?:you can|possible|it can)\b"


class NotUnderstood(ValueError):
    pass


def _number(text: str) -> float:
    text = text.strip().lower()
    return float(NUMBERS[text]) if text in NUMBERS else float(text)


def _mass_kg(text: str) -> float | None:
    found = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kilograms?|g|grams?)\b", text)
    if not found:
        return None
    value = float(found.group(1))
    return value if found.group(2).startswith("k") else value / 1000.0


def _cycle_s(text: str) -> float | None:
    per = re.search(NUMBER + r"\s*(?:times|lifts|x)?\s*(?:a|per|each|every)\s*minute", text)
    if per:
        return 60.0 / _number(per.group(1))
    every = re.search(r"every\s*" + NUMBER + r"?\s*(seconds?|secs?|s|minutes?|mins?)\b", text)
    if every:
        count = _number(every.group(1)) if every.group(1) else 1.0
        return count * (60.0 if every.group(2).startswith("m") else 1.0)
    if re.search(AS_OFTEN, text):
        return FASTEST_CYCLE_S
    return None


def _minutes(text: str) -> float | None:
    found = re.search(r"for\s*" + NUMBER + r"\s*(hours?|hrs?|h|minutes?|mins?|min)\b", text)
    if not found:
        return None
    value = _number(found.group(1))
    return value * 60.0 if found.group(2).startswith("h") else value


def _plain(text: str) -> str:
    return " ".join(text.lower().replace("-", " ").split())


def carries(text: str) -> bool:
    return re.search(CARRY, _plain(text)) is not None


def parts(text: str) -> dict[str, float | None]:
    lowered = _plain(text)
    return {"weight": _mass_kg(lowered), "how often": _cycle_s(lowered), "how long": _minutes(lowered)}


def read(text: str, cuts_at_c: float) -> Spec:
    found = parts(text)
    missing = [name for name, value in found.items() if value is None]
    if missing:
        raise NotUnderstood("I could not read " + ", ".join(missing))
    return Spec(cube_kg=found["weight"], lift_m=LIFT_M, cycle_s=found["how often"], minutes=found["how long"], stop_at_c=stop_at(cuts_at_c), carry=carries(text))
