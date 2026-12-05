import os
from dataclasses import dataclass
from pathlib import Path

ARM_MODES = ("auto", "sim", "sim-real", "real", "away")
AGENT_CHOICES = ("auto", "claude", "codex", "gemini", "vertex", "none")
COMPUTE_CHOICES = ("mac", "gpu")
LOGIN_CHOICES = ("local", "open", "workos")


PREFIX = "QURIE_"
OLD_PREFIXES = ("SOAK_",)
HOME_DIR = ".qurie"
OLD_HOME_DIRS = (".soak",)


def env(name: str, default: str | None = None) -> str | None:
    for prefix in (PREFIX, *OLD_PREFIXES):
        value = os.environ.get(prefix + name)
        if value is not None:
            return value
    return default


def default_home(base: Path) -> Path:
    named = env("HOME")
    if named:
        return Path(named)
    home = base / HOME_DIR
    if home.exists():
        return home
    return next((base / old for old in OLD_HOME_DIRS if (base / old).exists()), home)


def _count(name: str) -> int | None:
    text = env(name, "")
    if not text:
        return None
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"{PREFIX}{name} must be a whole number of 1 or more")
    return int(text)


@dataclass(frozen=True)
class Settings:
    home: Path
    arm: str = "auto"
    host: str = "127.0.0.1"
    port: int = 8765
    agent: str = "auto"
    compute: str = "mac"
    login: str = "local"
    budget_usd: float = 5.0
    month_usd: float = 25.0
    task_budget_usd: float | None = None
    rounds: int | None = None
    check_worlds: int | None = None
    final_round: bool = True
    agree_motion: bool = True

    @classmethod
    def from_env(cls, cwd: Path | None = None) -> "Settings":
        base = Path(cwd or Path.cwd())
        home = default_home(base)
        arm = env("ARM", "auto")
        if arm not in ARM_MODES:
            raise ValueError(f"QURIE_ARM must be one of {', '.join(ARM_MODES)}")
        host = env("HOST", "127.0.0.1")
        port = int(env("PORT", "8765"))
        agent = env("AGENT", "auto")
        if agent not in AGENT_CHOICES:
            raise ValueError(f"QURIE_AGENT must be one of {', '.join(AGENT_CHOICES)}")
        compute = env("COMPUTE", "mac")
        if compute not in COMPUTE_CHOICES:
            raise ValueError(f"QURIE_COMPUTE must be one of {', '.join(COMPUTE_CHOICES)}")
        login = env("LOGIN", "local")
        if login not in LOGIN_CHOICES:
            raise ValueError(f"QURIE_LOGIN must be one of {', '.join(LOGIN_CHOICES)}")
        budget_usd = float(env("BUDGET_USD", "5"))
        month_usd = float(env("MONTH_USD", "25"))
        if budget_usd < 0 or month_usd < 0:
            raise ValueError("QURIE_BUDGET_USD and QURIE_MONTH_USD must be 0 or more")
        task = env("TASK_BUDGET_USD", "")
        task_budget_usd = float(task) if task else None
        if task_budget_usd is not None and task_budget_usd < 0:
            raise ValueError("QURIE_TASK_BUDGET_USD must be 0 or more")
        rounds = _count("ROUNDS")
        check_worlds = _count("CHECK_WORLDS")
        final_round = env("FINAL_ROUND", "1") != "0"
        agree_motion = env("AGREE_MOTION", "1") != "0"
        return cls(
            home=home,
            arm=arm,
            host=host,
            port=port,
            agent=agent,
            compute=compute,
            login=login,
            budget_usd=budget_usd,
            month_usd=month_usd,
            task_budget_usd=task_budget_usd,
            rounds=rounds,
            check_worlds=check_worlds,
            final_round=final_round,
            agree_motion=agree_motion,
        )

    def path(self, *parts: str) -> Path:
        return self.home.joinpath(*parts)
