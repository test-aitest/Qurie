import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

FACTS_BEGIN = "<!--- gbrain:facts:begin -->"
FACTS_END = "<!--- gbrain:facts:end -->"
TIMELINE = "<!-- timeline -->"
FACT_HEAD = "| # | claim | kind | confidence | visibility | notability | valid_from | valid_until | source | context |"
FACT_RULE = "|---|-------|------|------------|------------|------------|------------|-------------|--------|---------|"
FOLDERS = {"robot": "robots", "joint": "joints", "task": "tasks", "job": "jobs", "finding": "findings", "fix": "fixes"}


@dataclass(frozen=True)
class Fact:
    claim: str
    valid_from: str
    source: str
    valid_until: str = ""
    kind: str = "fact"
    confidence: float = 1.0

    def row(self, number: int) -> str:
        cells = [str(number), self.claim, self.kind, f"{self.confidence:g}", "world", "medium", self.valid_from, self.valid_until, self.source, ""]
        return "| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |"


@dataclass
class Page:
    slug: str
    meta: dict
    summary: str = ""
    facts: list[Fact] = field(default_factory=list)
    timeline: list[tuple[str, str]] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return str(self.meta.get("type", ""))


def render(page: Page) -> str:
    head = ["---", *(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in page.meta.items()), "---"]
    body = [page.summary.strip(), ""]
    if page.facts:
        body += ["## Facts", FACTS_BEGIN, FACT_HEAD, FACT_RULE, *(fact.row(n) for n, fact in enumerate(page.facts, 1)), FACTS_END, ""]
    body += [TIMELINE, "## Timeline", *(f"- **{day}** | {text}" for day, text in page.timeline)]
    return "\n".join(head + body) + "\n"


def _fact(line: str) -> Fact:
    cells = [cell.strip() for cell in line.strip().strip("|").split(" | ")]
    return Fact(claim=cells[1], kind=cells[2], confidence=float(cells[3]), valid_from=cells[6], valid_until=cells[7], source=cells[8])


def parse(slug: str, text: str) -> Page:
    lines = text.splitlines()
    end = lines.index("---", 1)
    meta = {}
    for line in lines[1:end]:
        key, value = line.split(": ", 1)
        meta[key] = json.loads(value)
    rest = lines[end + 1 :]
    mark = rest.index(TIMELINE) if TIMELINE in rest else len(rest)
    top, bottom = rest[:mark], rest[mark + 1 :]
    facts: list[Fact] = []
    if FACTS_BEGIN in top:
        start, stop = top.index(FACTS_BEGIN), top.index(FACTS_END)
        facts = [_fact(line) for line in top[start + 3 : stop]]
        top = top[: start - 1] if start and top[start - 1] == "## Facts" else top[:start]
    timeline = []
    for line in bottom:
        if line.startswith("- **"):
            day, text = line[4:].split("** | ", 1)
            timeline.append((day, text))
    return Page(slug, meta, "\n".join(top).strip(), facts, timeline)


class Brain:
    def __init__(self, root: Path):
        self.root = Path(root)

    def file(self, slug: str) -> Path:
        return self.root / f"{slug}.md"

    def read(self, slug: str) -> Page | None:
        try:
            return parse(slug, self.file(slug).read_text())
        except (OSError, ValueError):
            return None

    def write(self, page: Page) -> None:
        path = self.file(page.slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        spare = path.with_suffix(".md.part")
        spare.write_text(render(page))
        os.replace(spare, path)

    def each(self, kind: str) -> Iterator[Page]:
        folder = self.root / FOLDERS[kind]
        if not folder.is_dir():
            return
        for path in sorted(folder.rglob("*.md")):
            page = self.read(path.relative_to(self.root).with_suffix("").as_posix())
            if page is not None and page.kind == kind:
                yield page
