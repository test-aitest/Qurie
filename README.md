<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/qurie-logo-white.svg">
  <img src="web/public/brand/qurie-logo-black.svg" alt="Qurie" height="64">
</picture>

# Qurie

Qurie teaches a robot arm to repeat a task for a long time without its motors overheating, and proves it in a sim before the arm runs it.

You write one sentence, like "Lift a 200 g weight 6 times a minute for an hour". Qurie then:

1. Runs heat calibration on the arm. The arm repeats the task motion with the weight until a motor reaches the stop temperature, then folds and cools. Qurie measures how all 6 motors heat and cool, and fits the motors' thermal resistance and capacity.
2. Learns the task in a heat-aware MuJoCo sim, on your Mac or on a cloud GPU on Modal. Each cycle the learned policy picks where to reach, how high to lift, how fast to move, how long to rest and the wrist angle.
3. Checks the plan in 1,000 new sim worlds, with rooms from 20 to 32 °C and other weights, motors, supplies and delays. It passes only when 99% of the worlds hold the whole task and none reaches the stop temperature.
4. Seals a prediction of the shoulder temperature with its sha256, and commits it to a local Git history before the run.
5. Runs the plan on the arm and compares every move with a sim twin.

## What it does

- Reads the motors of an SO-101 arm over USB (Feetech STS3215), or runs a sim arm that answers on the same bus when no arm is connected.
- Brings a new arm into the sim. It finds each joint's limits, then nudges each joint 2° to check its direction, its pull against gravity and how fast it answers.
- Carries a held weight. Say carry, or back and forth, in the sentence, or tell the screens how many grams are fixed to the gripper. Every path then leaves room for the load below the gripper. On a real arm with no weight fixed yet, heat calibration first moves without it, asks you to put it in the gripper, and checks that the motors feel it.
- Learns in rounds. Each round learns, checks the result in a realistic sim with the arm's measured delay and sag, and changes one setting. It stops when 3 rounds in a row gain less than 2%, or when the task's budget is used.
- Re-plans the live run each cycle. At the start of every cycle the policy reads the motor temperatures just measured on the arm and picks the next cycle from them.
- Reuses heat values. If a real arm's heat values are from the same arm and less than 7 days old, a new task starts learning from them and skips heat calibration.
- Keeps every job in its own folder under `jobs/`: the task, heat calibration, the 1,000-world check, the sealed prediction and the run. The folder is committed to a local Git history, so the prediction's commit comes before the run's.

## Memory and fix advice

Qurie keeps what it learns about each arm as pages in `brain/`. There are pages for the robot, its joints, tasks, jobs, findings and fixes. A joint page holds its heat values from heat calibration. A job page says how the job ended. A finding says what a tuning round showed. A fix page says whether a lighter task held.

A new task on an arm with history starts from the best settings learned before. `qurie_memory` and the screens tell what Qurie remembers. The pages follow a GBrain schema, and `qurie brain` shows how to open them in GBrain.

When learning stalls or the 1,000-world check fails, the agent reads numbered evidence from these pages and suggests one lighter task: less weight, fewer lifts a minute or fewer minutes. Each sentence cites its evidence. Qurie refuses a fix that asks for more than the request or repeats one that did not hold. Try the fix in the screens, with `qurie try-fix`, or with `qurie_try_fix`.

## Requirements

- macOS on Apple silicon, or Linux
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Optional: an SO-101 arm on USB
- Optional: an agent CLI (Claude Code, Codex or Gemini CLI) to read sentences the fixed-form reader can't and to suggest fixes
- Optional: a [Modal](https://modal.com) account with a payment method, to learn on a cloud GPU or with no computer attached

## Start

```sh
uv run qurie doctor
uv run qurie serve
```

`qurie serve` opens the screens in your browser. Without an arm on USB it uses the sim arm. The old command name `soak` still works.

## Use it from an agent

The skill in `skills/qurie/SKILL.md` shows an agent how to drive Qurie from the shell:

```sh
uv run qurie status
uv run qurie task "Lift a 200 g weight 6 times a minute for an hour." --wait
uv run qurie heat --wait
uv run qurie learn --wait
uv run qurie run --wait
```

The last line of `qurie status` starts with `Next:` and says what to do. `qurie stop`, `qurie resume` and `qurie fold --wait` stop, resume and fold the arm.

`qurie mcp` serves the same session over MCP on stdio. Its tools are `qurie_status`, `qurie_task`, `qurie_heat_test`, `qurie_learn`, `qurie_try_fix`, `qurie_memory`, `qurie_run`, `qurie_fold`, `qurie_stop` and `qurie_resume`.

```sh
claude mcp add qurie -- uv run --directory /path/to/qurie qurie mcp
codex mcp add qurie -- uv run --directory /path/to/qurie qurie mcp
```

`qurie serve` also answers MCP over HTTP at `/mcp`, with the launch token as a bearer token.

## Learn on a cloud GPU

```sh
uv run modal setup
QURIE_COMPUTE=gpu uv run qurie serve
```

With `QURIE_COMPUTE=gpu`, learning runs 8,192 sim arms at once with MuJoCo Warp on an NVIDIA L40S in a Modal Sandbox. It runs on your own Modal account and is billed by the second. The box gets only the task, the heat values and the learning settings, and has no network. The 1,000-world check runs on Modal CPUs. Stop turns the boxes off. Set `QURIE_TASK_BUDGET_USD` to cap one task, and a budget in Modal to cap the account.

## Learn with no computer attached

```sh
uv run qurie away start "Lift a 200 g weight 6 times a minute for an hour."
uv run qurie away fetch
```

`qurie away start` packs the arm's saved record and the memory and sends them to a Modal function. There it plans, learns on Modal GPUs and runs the 1,000-world check, using the arm's saved heat values instead of heat calibration. It goes on after this computer sleeps or goes offline. The arm must have been connected once, and its heat values must be from the last 7 days.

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
| `QURIE_COMPUTE` | `mac`, `gpu` | `mac` |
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

## License

Qurie is licensed under the [Apache License 2.0](LICENSE). See also [NOTICE](NOTICE). The fonts, libraries, robot images and logos from others are listed with their licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
