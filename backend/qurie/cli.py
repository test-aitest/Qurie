import argparse
import json
import secrets
import sys
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

from qurie import client, doctor
from qurie.settings import Settings, env

STATUS_MARK = {"ok": "ok  ", "warn": "warn", "fail": "FAIL"}
MOTION_KEYS = ("shoulder_deg", "elbow_deg", "wrist_deg", "every_s", "reach_cm", "height_cm", "lift_cm")


def _doctor(settings: Settings, args: argparse.Namespace) -> int:
    rows = doctor.run(settings)
    width = max(len(row.name) for row in rows)
    for row in rows:
        print(f"{STATUS_MARK[row.status]}  {row.name.ljust(width)}  {row.detail}")
    return 1 if any(row.status == "fail" for row in rows) else 0


def _serve(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn

    from qurie.server.app import create_app

    key = env("ACCESS_KEY")
    token = key or secrets.token_urlsafe(24)
    port = args.port or settings.port
    app = create_app(settings, token, keyed=bool(key))
    if settings.login == "workos":
        from qurie.server import workos_login

        workos_login.mount(app, workos_login.Config.from_env())
    if settings.login != "local":
        print(f"Qurie is serving on {settings.host}:{port}, sign-in: {settings.login}")
        uvicorn.run(app, host=settings.host, port=port, log_level="warning", proxy_headers=True, forwarded_allow_ips="*")
        return 0
    url = f"http://{settings.host}:{port}/#t={token}"
    print(f"Qurie is running at {url}")
    if not args.no_open:
        webbrowser.open(url)
    client.announce(settings, f"http://{settings.host}:{port}", token)
    try:
        uvicorn.run(app, host=settings.host, port=port, log_level="warning")
    finally:
        client.forget(settings)
    return 0


CLI_NEXT = {
    "task": 'qurie task "<what the robot should do>"',
    "heat": "qurie heat --wait",
    "resume": "qurie resume",
    "stop": "qurie stop",
    "run": "qurie run --wait",
    "fold": "qurie fold --wait",
    "try_fix": "qurie try-fix --wait",
    "motion_ok": "qurie motion ok --wait",
    "motion_change": 'qurie motion change "<what to change>" --wait',
    "motion_choose": "qurie motion choose <choice> --wait",
}


def _drive(
    settings: Settings,
    action: str,
    payload: dict,
    done: Callable[[dict], bool] | None,
    wait: bool,
    timeout_s: float = 3600.0,
) -> int:
    try:
        link = client.Client.connect(settings)
        link.act(action, **payload)
        state = link.wait(done, timeout_s) if wait and done else link.state()
    except (client.NotRunning, client.Refused, TimeoutError) as error:
        print(error, file=sys.stderr)
        return 1
    for line in client.describe(state, CLI_NEXT):
        print(line)
    if state["error"]:
        print(state["error"], file=sys.stderr)
        return 1
    return 0


def _status(settings: Settings, args: argparse.Namespace) -> int:
    try:
        state = client.Client.connect(settings).state()
    except (client.NotRunning, client.Refused) as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(state, indent=2))
        return 0
    for line in client.describe(state, CLI_NEXT):
        print(line)
    return 0


def _task(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "send", {"text": args.text}, client.planned, args.wait)


def _heat(settings: Settings, args: argparse.Namespace) -> int:
    if args.what == "import":
        return _heat_import(settings, args)
    return _drive(settings, "start_test", {}, client.tested, args.wait)


def _heat_import(settings: Settings, args: argparse.Namespace) -> int:
    from qurie.arm import body
    from qurie.heat import fit, lab_import

    if not args.folders:
        print("Name one or more heat-lab run folders", file=sys.stderr)
        return 1
    try:
        found = lab_import.import_runs(args.folders, settings.path("robot", fit.THERMAL_FILE), body.path_for(settings), args.port)
    except lab_import.ImportRefused as error:
        print(error, file=sys.stderr)
        return 1
    for line in lab_import.lines(found):
        print(line)
    if found.saved:
        from qurie.brain import memory, notes, pages

        brain, robot = pages.Brain(settings.path("brain")), notes.robot_slug("real")
        notes.imported(brain, robot, found.cert, [run.folder.name for run in found.runs], time.strftime("%Y-%m-%d"))
        memory.remember_heat(brain, robot, settings.path("robot", fit.THERMAL_FILE), body.path_for(settings), lab_import.knobs(found), "import")
    return 0 if found.saved else 1


def _motion_ok(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "motion_ok", {}, client.planned, args.wait)


def _motion_choose(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "motion_choose", {"choice": args.choice}, client.planned, args.wait)


def _motion_change(settings: Settings, args: argparse.Namespace) -> int:
    values = {key: getattr(args, key) for key in MOTION_KEYS if getattr(args, key) is not None}
    if args.kind:
        values["kind"] = args.kind
    if not args.text and not values:
        print("Say what to change, or give the numbers", file=sys.stderr)
        return 1
    payload = {"text": args.text, **({"values": values} if values else {})}
    return _drive(settings, "motion_change", payload, client.planned, args.wait)


def _learn(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "learn", {}, client.learned, args.wait)


def _run(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "run_live", {}, client.ran, args.wait, client.RUN_WAIT_S)


def _fold(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "fold", {}, client.ran, args.wait, client.RUN_WAIT_S)


def _try_fix(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "try_fix", {}, client.learned, args.wait)


def _stop(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "stop", {}, None, False)


def _resume(settings: Settings, args: argparse.Namespace) -> int:
    return _drive(settings, "resume", {}, None, False)


def _mcp(settings: Settings, args: argparse.Namespace) -> int:
    from qurie import mcp_server

    mcp_server.build(settings).run("stdio")
    return 0


def _brain(settings: Settings, args: argparse.Namespace) -> int:
    from importlib import resources

    brain = settings.path("brain")
    pack = resources.files("qurie.brain").joinpath("pack.yaml")
    print(f"Qurie keeps what it learns about each arm in {brain}, as GBrain pages.")
    print("To read and search it with GBrain, run:")
    print("  mkdir -p ~/.gbrain/schema-packs/qurie")
    print(f"  cp {pack} ~/.gbrain/schema-packs/qurie/pack.yaml")
    print("  gbrain schema use qurie")
    print(f"  gbrain sources add qurie --path {brain}")
    print("  gbrain sync --source qurie")
    return 0


def _robot_add(settings: Settings, args: argparse.Namespace) -> int:
    from qurie.robots import store

    try:
        robot = store.add(settings, args.name)
    except store.StoreError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Added {robot.entry.display_name} from MuJoCo Menagerie {robot.lock['commit'][:8]}, {robot.lock['license']}")
    return 0


AWAY_ENV = ("ROUNDS", "FINAL_ROUND", "TASK_BUDGET_USD", "CHECK_WORLDS")


def _away_start(settings: Settings, args: argparse.Namespace) -> int:
    from qurie.learn import cloud

    if not settings.path("robot", "calibration.json").exists():
        print("Connect the arm once first, so its record can go to the cloud", file=sys.stderr)
        return 1
    forwarded = {"QURIE_COMPUTE": "gpu", **{f"QURIE_{name}": value for name in AWAY_ENV if (value := env(name)) is not None}}
    motion = None
    if args.motion_from:
        saved = settings.path("jobs", args.motion_from, "spec.json")
        motion = (json.loads(saved.read_text()).get("spec") or {}).get("motion") if saved.is_file() else None
        if not motion:
            print(f"Job {args.motion_from} has no agreed motion", file=sys.stderr)
            return 1
    run = cloud.start_away(settings.home, args.text, forwarded, motion)
    runs = settings.path("away.json")
    kept = json.loads(runs.read_text()) if runs.is_file() else []
    runs.write_text(json.dumps([*kept, {"run": run, "text": args.text, "at": time.strftime("%Y-%m-%d %H:%M")}], indent=2) + "\n")
    print(f"Learning in the cloud as {run}. It goes on without this computer. Fetch it with: qurie away fetch {run}")
    return 0


def _away_fetch(settings: Settings, args: argparse.Namespace) -> int:
    from qurie.learn import cloud

    runs = settings.path("away.json")
    run = args.cloud_run or (json.loads(runs.read_text())[-1]["run"] if runs.is_file() else "")
    if not run:
        print("Name the cloud run to fetch", file=sys.stderr)
        return 1
    result, jobs = cloud.fetch_away(settings.home, run)
    if result is None:
        print(f"{run} is still learning in the cloud")
        return 2
    checked = result.get("gate") or {}
    if checked:
        print(f"{run}: {checked.get('held')} of {checked.get('of')} worlds held the hour, {'passed' if checked.get('passed') else 'did not pass'}")
    if result.get("error"):
        print(f"{run} stopped: {result['error']}")
    for job in jobs:
        print(f"Fetched plan {job}. Open it on the arm with the app's reopen")
    return 0 if jobs else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qurie",
        description="Measure, simulate and prove how long a robot arm can work before its motors overheat.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check this computer, the robot model and the arm").set_defaults(run=_doctor)
    serve = commands.add_parser("serve", help="Open the Qurie screens in your browser")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--no-open", action="store_true")
    serve.set_defaults(run=_serve)
    robot = commands.add_parser("robot", help="Add or show the robot")
    robot_commands = robot.add_subparsers(dest="robot_command", required=True)
    add = robot_commands.add_parser("add", help="Add a robot model from MuJoCo Menagerie")
    add.add_argument("name")
    add.set_defaults(run=_robot_add)
    status = commands.add_parser("status", help="Show what Qurie is doing and what to do next")
    status.add_argument("--json", action="store_true", help="Print the full state as JSON")
    status.set_defaults(run=_status)
    task = commands.add_parser("task", help="Tell Qurie what the robot should do")
    task.add_argument("text")
    task.add_argument("--wait", action="store_true", help="Wait until the task is read and planned")
    task.set_defaults(run=_task)
    heat = commands.add_parser("heat", help="Run heat calibration on the arm, or import measured heat-lab runs")
    heat.add_argument("what", nargs="?", choices=["import"], help="import: fit heat-lab run folders and save them as this arm's heat values")
    heat.add_argument("folders", nargs="*", type=Path, help="heat-lab run folders, each with samples.jsonl and summary.json")
    heat.add_argument("--port", help="the arm's port, if the runs do not name it")
    heat.add_argument("--wait", action="store_true", help="Wait until heat calibration is done")
    heat.set_defaults(run=_heat)
    agree = commands.add_parser("motion", help="Agree on the motion before learning: fix it, or ask for a change")
    agree_commands = agree.add_subparsers(dest="motion_command", required=True)
    agree_ok = agree_commands.add_parser("ok", help="Fix the proposed motion and plan heat calibration")
    agree_ok.add_argument("--wait", action="store_true", help="Wait until heat calibration is planned")
    agree_ok.set_defaults(run=_motion_ok)
    choose = agree_commands.add_parser("choose", help="Answer Qurie's question about the motion with one of its choices")
    choose.add_argument("choice")
    choose.add_argument("--wait", action="store_true", help="Wait until the motion is proposed again")
    choose.set_defaults(run=_motion_choose)
    change = agree_commands.add_parser("change", help="Ask for a change to the proposed motion, in words or numbers")
    change.add_argument("text", nargs="?", default="")
    change.add_argument("--kind", choices=["swing", "lift"], help="Switch the motion type; give all its numbers")
    for key in MOTION_KEYS:
        change.add_argument(f"--{key.replace('_', '-')}", dest=key, type=float)
    change.add_argument("--wait", action="store_true", help="Wait until the changed motion is proposed")
    change.set_defaults(run=_motion_change)
    learn = commands.add_parser("learn", help="Start learning in the sim")
    learn.add_argument("--wait", action="store_true", help="Wait until learning finishes or pauses")
    learn.set_defaults(run=_learn)
    run = commands.add_parser("run", help="Run the learned task on the arm, compared with the sim")
    run.add_argument("--wait", action="store_true", help="Wait until it finishes or stops")
    run.set_defaults(run=_run)
    fold = commands.add_parser("fold", help="Fold the stopped arm and turn the motors off")
    fold.add_argument("--wait", action="store_true", help="Wait until the arm is folded")
    fold.set_defaults(run=_fold)
    try_fix = commands.add_parser("try-fix", help="Learn and check the lighter task Qurie suggested")
    try_fix.add_argument("--wait", action="store_true", help="Wait until it is checked or stalls again")
    try_fix.set_defaults(run=_try_fix)
    commands.add_parser("stop", help="Stop heat calibration, the learning or the run").set_defaults(run=_stop)
    commands.add_parser("resume", help="Resume heat calibration, the learning or the run").set_defaults(run=_resume)
    commands.add_parser("mcp", help="Serve Qurie to an agent over MCP on stdio").set_defaults(run=_mcp)
    commands.add_parser("brain", help="Show how to open what Qurie remembers in GBrain").set_defaults(run=_brain)
    away = commands.add_parser("away", help="Learn a task in the cloud while the arm is away, then fetch the plan")
    away_commands = away.add_subparsers(dest="away_command", required=True)
    away_start = away_commands.add_parser("start", help="Start learning in the cloud; it goes on without this computer")
    away_start.add_argument("text")
    away_start.add_argument("--motion-from", metavar="JOB", help="learn with the motion agreed in this job")
    away_start.set_defaults(run=_away_start)
    away_fetch = away_commands.add_parser("fetch", help="Fetch a plan learned in the cloud so the app can open it")
    away_fetch.add_argument("cloud_run", nargs="?", default="", metavar="run")
    away_fetch.set_defaults(run=_away_fetch)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(Settings.from_env(), args)
