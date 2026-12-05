# Using Qurie

This page has the details the [README](../README.md) leaves out: driving Qurie from an agent, the cloud options, the settings and the safety rules.

## Use it from an agent

The skill in [`skills/qurie/SKILL.md`](../skills/qurie/SKILL.md) shows an agent how to drive Qurie from the shell:

```sh
uv run qurie status
uv run qurie task "Lift a 200 g weight 6 times a minute for an hour." --wait
uv run qurie motion ok --wait
uv run qurie heat --wait
uv run qurie learn --wait
uv run qurie run --wait
```

The last line of `qurie status` starts with `Next:` and says what to do. `qurie motion choose <choice>` answers an A or B question, and `qurie motion change "<what to change>"` asks for a different motion. `qurie stop`, `qurie resume` and `qurie fold --wait` stop, resume and fold the arm.

`qurie mcp` serves the same session over MCP on stdio. Its tools are `qurie_status`, `qurie_task`, `qurie_motion_choose`, `qurie_motion_change`, `qurie_motion_ok`, `qurie_heat_test`, `qurie_learn`, `qurie_try_fix`, `qurie_memory`, `qurie_run`, `qurie_fold`, `qurie_stop` and `qurie_resume`.

```sh
claude mcp add qurie -- uv run --directory /path/to/qurie qurie mcp
codex mcp add qurie -- uv run --directory /path/to/qurie qurie mcp
```

`qurie serve` also answers MCP over HTTP at `/mcp`, with the launch token as a bearer token.

## Where the learning runs

By default (`QURIE_COMPUTE=mac`) Qurie learns and runs the 1,000-world check on the computer it runs on, or inside its container when it is hosted. The [Dockerfile](../Dockerfile) builds that hosted setup: the sim arm, learning inside the container, and Gemini on Vertex AI reading the sentences.

### Optional: a cloud GPU on Modal

```sh
uv run modal setup
QURIE_COMPUTE=gpu uv run qurie serve
```

With `QURIE_COMPUTE=gpu`, learning runs 8,192 sim arms at once with MuJoCo Warp on an NVIDIA L40S in a Modal Sandbox. It runs on your own Modal account and is billed by the second. The box gets only the task, the heat values and the learning settings, and has no network. The 1,000-world check runs on Modal CPUs. Stop turns the boxes off. Set `QURIE_TASK_BUDGET_USD` to cap one task, and a budget in Modal to cap the account.

### Optional: learn with no computer attached

```sh
uv run qurie away start "Lift a 200 g weight 6 times a minute for an hour."
uv run qurie away fetch
```

This also needs a Modal account. `qurie away start` packs the arm's saved record and the memory and sends them to a Modal function. There it plans, learns and runs the 1,000-world check, using the arm's saved heat values instead of heat calibration. It goes on after this computer sleeps or goes offline. The arm must have been connected once, and its heat values must be from the last 7 days.

`qurie away fetch` brings back the last run started from this computer, or the run you name. It prints how many worlds held and puts the plan in `jobs/`. While the run is still learning, it says so and exits with code 2.

To run a fetched plan, connect the arm and start `qurie serve`. The app's `reopen` action opens the job you name, or without one the newest plan that passed the 1,000-world check. It checks the policy file's sha256 and loads the task, the check and the sealed prediction. The arm stays still until you start the run.

```sh
uv run python -c "from soak import client; from soak.settings import Settings; client.Client.connect(Settings.from_env()).act('reopen', job='<job>')"
```

## Settings

| Variable | Values | Default |
| --- | --- | --- |
| `QURIE_HOME` | folder for the robot, jobs, policies and memory | `.qurie` |
| `QURIE_ARM` | `auto`, `sim`, `sim-real` (a sim arm with the real arm's delay, sag, current and temperature readings), `real` | `auto` |
| `QURIE_AGENT` | `auto`, `claude`, `codex`, `gemini`, `vertex` (Gemini on Vertex AI), `none` | `auto` |
| `QURIE_HOST` | address for the screens | `127.0.0.1` |
| `QURIE_PORT` | port for the screens | `8765` |
| `QURIE_COMPUTE` | `mac` (this computer or its container), `gpu` (Modal) | `mac` |
| `QURIE_LOGIN` | `local` (this computer, with a launch token), `open` (anyone with the address, each with their own budget) | `local` |
| `QURIE_BUDGET_USD` | cloud spend for each person when `open` | `5` |
| `QURIE_MONTH_USD` | cloud spend for everyone in a month when `open` | `25` |
| `QURIE_TASK_BUDGET_USD` | cloud spend for one task | no cap |
| `QURIE_ROUNDS` | most learning rounds for a task | `8` |
| `QURIE_CHECK_WORLDS` | sim worlds in each round's check | `128` |
| `QURIE_FINAL_ROUND` | `0` skips the last round, which learns the best settings again with 8,192 worlds on the GPU | `1` |
| `QURIE_VERTEX_MODEL` | Gemini model that reads the task with `vertex` | `gemini-3.8-flash` |
| `QURIE_ADVISE_MODELS` | Gemini models that suggest fixes with `vertex`, comma-separated | `gemini-4-carbon,gemini-4-neon` |

Each setting is still read under its old `SOAK_` name when the `QURIE_` one is not set. If a `.soak` folder exists and `.qurie` does not, Qurie keeps using `.soak`.

## Safety

- Nothing moves until you start it. The arm moves only when you start a step: bringing in a new arm, heat calibration, the run or a fold. Clamp a real arm to the desk first.
- The stop temperature is 10 °C under the temperature at which the motors cut their power, which Qurie reads from the motors.
- Before heat calibration and the run, a preflight check reads the arm. It refuses to start if a motor does not answer, the supply is under 10.5 V, a motor is still warm, the arm is not at rest, or the path with a held weight comes too close to the desk.
- Heat calibration stops warming when a motor reaches the stop temperature, then folds the arm and lets it cool.
- During the run a watchdog stops and holds the arm when a motor stays at the stop temperature for 2 s, the supply drops under 10.5 V, the arm misses or garbles 3 replies in a row, or a joint is 10° off the sim. When a joint stalls or pushes against something, it stops and folds the arm back.
- The run is locked until the plan passes the 1,000-world check.
- While a real arm is powered, a separate sentinel process watches the app. If the app stops answering for 2 s or quits, the sentinel ends it, folds the arm back along the path it came, turns the motors off at rest and shows a notification. If it cannot fold the arm, it holds it.
- Stop, or Esc, stops heat calibration, the learning or the run at any time and holds the arm where it is. Fold moves the arm to rest and turns the motors off.
- Contact is caught only from the motors' load and lag. It has not been tried with a hand reaching in, so keep hands away while the arm moves.

## Build the screens

The built screens ship in `src/soak/webui`. To rebuild them:

```sh
cd web
bun install
bun run build
```

## Robot model

The SO-101 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), pinned to one version and checked by sha256, under its own license.
