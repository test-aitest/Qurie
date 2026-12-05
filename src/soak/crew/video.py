import json
import math
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_BYTES = 200 * 1024 * 1024
TYPES = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/x-m4v": ".m4v"}
ID = re.compile(r"^video-[0-9a-f]{8}\.(mp4|mov|m4v)$")
NAME_LIMIT = 120
SAMPLE_FPS = 10.0
SAMPLE_WIDTH = 64
LONGEST_S = 120.0
MIN_PERIOD_S = 0.8
MAX_PERIOD_S = 12.0
PICK_SHARE = 0.3
FLAT_SHARE = 0.15
SHEET_TILES = 24
SHEET_RATE = 2.0
TILE_HIGH = 240
TILE_WIDE = 180
LABEL_HIGH = 24
SCALE = 2
GAP = 4
SHEET_NAME = "sheet.jpg"
TIMEOUT_S = 120.0
INSTALL = "ffmpeg is not installed, so I cannot read videos. Install it with: brew install ffmpeg"
GLYPHS = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "s": ("00000", "00000", "01111", "10000", "01110", "00001", "11110"),
    " ": ("00000",) * 7,
}


class VideoRefused(ValueError):
    pass


@dataclass(frozen=True)
class Clip:
    duration_s: float
    width: int
    height: int


@dataclass(frozen=True)
class Timing:
    duration_s: float
    period_s: float | None
    moves_at: list[float] = field(default_factory=list)

    def view(self) -> dict:
        return {"duration_s": round(self.duration_s, 2), "period_s": None if self.period_s is None else round(self.period_s, 2), "moves_at": self.moves_at}

    def said(self) -> str:
        if self.period_s is None:
            return f"The clip is {self.duration_s:.1f} s long. No clear repeat was found in the frames."
        moves = ", ".join(f"{t:g}" for t in self.moves_at)
        return f"The clip is {self.duration_s:.1f} s long. Measured from the frames, the motion repeats every {self.period_s:.2f} s; the fastest moment of each repeat is at {moves} s."


@dataclass(frozen=True)
class Reading:
    clip: Clip
    timing: Timing
    sheet: Path
    times: list[float]


def tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise VideoRefused(INSTALL)
    return found


def _run(argv: list[str]) -> bytes:
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as error:
        raise VideoRefused(f"Reading the video took longer than {TIMEOUT_S:g} s") from error
    if done.returncode != 0:
        lines = [line for line in done.stderr.decode(errors="replace").splitlines() if line.strip()]
        raise VideoRefused(f"I could not read the video: {(lines or ['ffmpeg failed'])[-1][:200]}")
    return done.stdout


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            return int(float(side["rotation"]))
    return int(float((stream.get("tags") or {}).get("rotate", 0) or 0))


def probe(path: Path) -> Clip:
    raw = _run(
        [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation:stream_tags=rotate:format=duration", "-of", "json", str(path)]
    )
    found = json.loads(raw or b"{}")
    streams = found.get("streams") or []
    if not streams or not streams[0].get("width"):
        raise VideoRefused("This file has no video in it")
    stream = streams[0]
    width, height = int(stream["width"]), int(stream["height"])
    if abs(_rotation(stream)) % 180 == 90:
        width, height = height, width
    duration = float((found.get("format") or {}).get("duration") or 0.0)
    if duration <= 0:
        raise VideoRefused("The video has no length")
    return Clip(duration_s=duration, width=width, height=height)


def _even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def frames(path: Path, fps: float, width: int, height: int, color: bool = False, seconds: float = LONGEST_S) -> np.ndarray:
    raw = _run([tool("ffmpeg"), "-v", "error", "-t", f"{seconds:g}", "-i", str(path), "-vf", f"fps={fps:g},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24" if color else "gray", "-"])
    shape = (height, width, 3) if color else (height, width)
    size = int(np.prod(shape))
    count = len(raw) // size
    if count == 0:
        raise VideoRefused("The video has no frames I could read")
    return np.frombuffer(raw[: count * size], np.uint8).reshape(count, *shape)


def timing(gray: np.ndarray, fps: float) -> Timing:
    shots = gray.astype(np.float32)
    count = len(shots)
    duration = count / fps
    energy = np.abs(np.diff(shots, axis=0)).mean(axis=(1, 2)) if count > 1 else np.zeros(0)
    lags = np.arange(max(1, round(MIN_PERIOD_S * fps)), min(round(MAX_PERIOD_S * fps), count // 2) + 1)
    if len(lags) < 3:
        return Timing(duration, None)
    apart = np.array([np.abs(shots[lag:] - shots[:-lag]).mean() for lag in lags])
    low, high = float(apart.min()), float(apart.max())
    if high <= 0 or (high - low) / high < FLAT_SHARE:
        return Timing(duration, None)
    bar = low + PICK_SHARE * (high - low)
    dips = [i for i in range(1, len(lags) - 1) if apart[i] <= apart[i - 1] and apart[i] <= apart[i + 1] and apart[i] <= bar]
    if not dips:
        return Timing(duration, None)
    at = dips[0]
    left, mid, right = apart[at - 1], apart[at], apart[at + 1]
    bend = left - 2 * mid + right
    shift = 0.5 * (left - right) / bend if bend > 0 else 0.0
    period = (lags[at] + shift) / fps
    return Timing(duration, float(period), _peaks(energy, fps, period))


def _peaks(energy: np.ndarray, fps: float, period: float) -> list[float]:
    order = np.argsort(energy)[::-1]
    taken: list[int] = []
    apart = 0.8 * period * fps
    for index in order:
        if all(abs(int(index) - other) >= apart for other in taken):
            taken.append(int(index))
    return sorted(round((index + 1.0) / fps, 1) for index in taken)


def _glyphs(text: str) -> np.ndarray:
    rows = [np.array([[cell == "1" for cell in row] for row in GLYPHS.get(char, GLYPHS[" "])]) for char in text]
    spaced = [np.pad(glyph, ((0, 0), (0, 1))) for glyph in rows]
    return np.kron(np.concatenate(spaced, axis=1), np.ones((SCALE, SCALE), bool))


def _label(text: str, width: int) -> np.ndarray:
    band = np.full((LABEL_HIGH, width, 3), 255, np.uint8)
    mark = _glyphs(text)[:, : max(0, width - 4)]
    top = (LABEL_HIGH - mark.shape[0]) // 2
    band[top : top + mark.shape[0], 4 : 4 + mark.shape[1]][mark] = (20, 20, 20)
    return band


def tile_size(clip: Clip) -> tuple[int, int]:
    if clip.height >= clip.width:
        return _even(TILE_HIGH * clip.width / clip.height), TILE_HIGH
    return _even(TILE_HIGH * 4 / 3), _even(TILE_HIGH * 4 / 3 * clip.height / clip.width)


def sheet(path: Path, clip: Clip, out: Path) -> list[float]:
    span = min(clip.duration_s, LONGEST_S)
    rate = min(SHEET_RATE, SHEET_TILES / span)
    wide, high = tile_size(clip)
    shots = frames(path, rate, wide, high, color=True, seconds=span)[:SHEET_TILES]
    times = [round(index / rate, 1) for index in range(len(shots))]
    columns = 6 if high > wide else 4
    rows = math.ceil(len(shots) / columns)
    cell_w, cell_h = wide + GAP, high + LABEL_HIGH + GAP
    board = np.full((rows * cell_h + GAP, columns * cell_w + GAP, 3), 255, np.uint8)
    for index, (shot, at) in enumerate(zip(shots, times, strict=True)):
        row, column = divmod(index, columns)
        top, left = GAP + row * cell_h, GAP + column * cell_w
        board[top : top + LABEL_HIGH, left : left + wide] = _label(f"{at:.1f} s", wide)
        board[top + LABEL_HIGH : top + LABEL_HIGH + high, left : left + wide] = shot
    out.parent.mkdir(parents=True, exist_ok=True)
    encode = [tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{board.shape[1]}x{board.shape[0]}", "-i", "-", "-frames:v", "1", "-q:v", "3", str(out)]
    try:
        done = subprocess.run(encode, input=board.tobytes(), capture_output=True, timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as error:
        raise VideoRefused("Making the contact sheet took too long") from error
    if done.returncode != 0 or not out.is_file():
        raise VideoRefused("I could not make the contact sheet from the video")
    return times


def read(path: Path, out: Path) -> Reading:
    clip = probe(path)
    width = SAMPLE_WIDTH
    gray = frames(path, SAMPLE_FPS, width, _even(width * clip.height / clip.width))
    found = timing(gray, SAMPLE_FPS)
    found = Timing(min(clip.duration_s, found.duration_s) if found.duration_s else clip.duration_s, found.period_s, found.moves_at)
    return Reading(clip=clip, timing=found, sheet=out, times=sheet(path, clip, out))


def clean_name(name: str) -> str:
    plain = "".join(char for char in Path(str(name).replace("\\", "/")).name if char.isprintable()).strip()
    return plain[:NAME_LIMIT] or "video"


def target(folder: Path, content_type: str, name: str) -> Path:
    kind = content_type.split(";")[0].strip().lower()
    suffix = TYPES.get(kind)
    if suffix is None:
        raise VideoRefused("Send a video: an .mp4 or .mov file")
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"video-{uuid.uuid4().hex[:8]}{suffix}"


def accept(path: Path, name: str) -> dict:
    try:
        with path.open("rb") as file:
            head = file.read(12)
        if len(head) < 12 or head[4:8] != b"ftyp":
            raise VideoRefused("This file is not an .mp4 or .mov video")
        size = path.stat().st_size
        if size > MAX_BYTES:
            raise VideoRefused(f"The video is over {MAX_BYTES // (1024 * 1024)} MB")
        try:
            duration = round(probe(path).duration_s, 2)
        except VideoRefused as error:
            if str(error) == INSTALL:
                duration = None
            else:
                raise
    except VideoRefused:
        path.unlink(missing_ok=True)
        raise
    kept = {"id": path.name, "name": clean_name(name), "bytes": size, "duration_s": duration}
    path.with_suffix(".json").write_text(json.dumps(kept) + "\n")
    return kept


def find(folder: Path, video_id: str) -> tuple[Path, dict]:
    if not isinstance(video_id, str) or not ID.match(video_id):
        raise VideoRefused("That is not a video sent here")
    path = folder / video_id
    facts = path.with_suffix(".json")
    if not path.is_file() or not facts.is_file():
        raise VideoRefused("That video is not in this task. Send it again")
    return path, json.loads(facts.read_text())
