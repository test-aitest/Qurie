<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/qurie-logo-white.svg">
  <img src="web/public/brand/qurie-logo-black.svg" alt="Qurie" height="64">
</picture>

# Qurie

Qurie lets a robot arm repeat a task for an hour without its motors overheating.

You type one sentence, like "Lift a 200 g weight 6 times a minute for an hour." Qurie works out a plan, tests it in a simulator, and only then runs it on the real arm. It runs on a Mac or Linux and works with the SO-101 arm (6 Feetech STS3215 motors), or with a sim arm if you have no robot.

A link to a hosted copy is shared on request.

## Why it matters

Small robot arms use cheap servo motors. Lift a weight again and again and a motor gets hot, then weak, and then it shuts off in the middle of the job. Today people guess and add rests. Qurie measures each motor's heat and plans around it.

## How it works

Qurie works like a small factory line. Each job moves through 8 stations. Each station makes one file, and code checks it before the next station starts.

<img src="docs/factory.svg" alt="Qurie's line: 1 spec, 2 motion (you say yes), 3 heat calibration (you click Start), 4 learn, 5 1,000-world test, 6 seal (Git commit 1), 7 real arm (you click Run, Git commit 2), 8 memory, which feeds the next job. Orange stations use a model, blue stations are code." width="100%">

- **Motion.** An agent proposes a motion and plays it on a sim arm. If your words can mean two things, it shows choice A and choice B.
- **Heat calibration.** The arm repeats the motion with the weight until a motor nears its limit, then folds and cools. Qurie measures how each of the 6 motors heats and cools.
- **1,000-world test.** After learning in a MuJoCo sim with that heat, the plan must finish the task in at least 990 of 1,000 new worlds: rooms from 20 to 32 °C, other motors, weights and power supplies.
- **Real arm.** The prediction is sealed first. Then, before each lift, Qurie reads the motor temperatures and picks the next lift from them.

<img src="docs/app-flow.gif" alt="The app: a sentence is typed, the agent shows choice A and choice B, one is picked, the motion is agreed and heat calibration is planned" width="100%">

## Results on a real arm

Measured on one SO-101 arm holding 200 g, on one day.

<img src="docs/result-shoulder.png" alt="Shoulder temperature: without Qurie it reached the 54 °C stop at 24.7 minutes; with Qurie it ran 60 minutes and peaked at 39 °C" width="100%">

| | Without Qurie | With Qurie |
| --- | --- | --- |
| Motion | Up and down, 15 times a minute, no rests | Qurie's plan: 6 times a minute, with rests, re-planned from temperature |
| How long it ran | 24.7 minutes, then the shoulder reached the 54 °C stop | 60 minutes, never stopped |
| Lifts | 370 | 360 |
| Hottest shoulder reading | 55 °C | 39 °C |

- Both did about the same number of lifts, but without Qurie the arm had to stop and cool at 24.7 minutes. With Qurie no one touched it for the whole hour.
- Qurie predicted the shoulder would warm by 12.3 °C over the hour. It warmed by 10.0 °C. The prediction was off by 1.3 °C on average and 2.3 °C at most. It guessed too hot, not too cool, which is the safe side.
- A harder motion, using the whole arm 20 times a minute, made the shoulder too weak to lift after 15.7 minutes without Qurie. A person had to hold the arm. Qurie refused that speed before moving, because the joints would have had to turn faster than the motors allow.
- A fairer test ran Qurie's own 6-a-minute path but without reading the temperatures. It stopped at 22.5 minutes because the power dropped, not because of heat. By then the elbow was at 49 °C and still rising. In [this chart](docs/result-same-plan.png), everything after 22.5 minutes is an estimate, not a measurement.

Limits: this is one arm, one weight and one run of each kind. In the fair test the run without Qurie started 3 to 4 °C warmer, because the room was warmer.

## The crew: who does what

The line is run by code ([server/session.py](backend/qurie/server/session.py)). A language model you already use (Claude Code, Codex, Gemini CLI, or Gemini on Vertex AI) fills three roles. Code fills the rest and checks the model's work.

| Role | What it does | Model or code | Where | What checks it |
| --- | --- | --- | --- | --- |
| Reader | Turns your sentence into the weight, how often and how long | Code first, a model if needed | [crew/reader.py](backend/qurie/crew/reader.py), [crew/agent.py](backend/qurie/crew/agent.py) | Each number must be in a set range |
| Motion proposer | Proposes the motion with a reason for each angle, asks A or B, can read a short video | Model | [crew/motion.py](backend/qurie/crew/motion.py), [crew/video.py](backend/qurie/crew/video.py) | Code refuses a motion too fast for the motors or too close to the desk. You say yes |
| Setup | Finds the arm's joint limits and directions, and checks the arm before heat calibration and the run | Code | [arm/setup.py](backend/qurie/arm/setup.py), [arm/preflight.py](backend/qurie/arm/preflight.py) | Will not start with a silent motor, under 10.5 V, a warm motor or an arm not at rest |
| Heat test | Runs heat calibration and fits how each motor heats and cools | Code | [heat/run.py](backend/qurie/heat/run.py), [heat/fit.py](backend/qurie/heat/fit.py) | Fits on the first 40% of the readings, checks on the rest |
| Coach | Learns with PPO in the sim, round by round, changing one setting each round | Code | [learn/coach.py](backend/qurie/learn/coach.py), [learn/tune.py](backend/qurie/learn/tune.py) | Each round is scored in a sim with the arm's measured delay and sag. Stops after 3 rounds under 2% better |
| Gate | Runs the 1,000-world test, makes the prediction and seals it | Code | [learn/gate.py](backend/qurie/learn/gate.py) | 990 of 1,000 must hold and none may reach the stop temperature, or the run stays locked |
| Fix advisor | Suggests one lighter task when learning stalls or the test fails | Model | [brain/advise.py](backend/qurie/brain/advise.py) | Every sentence must cite evidence. No more than you asked, no repeat of a failed fix, then 1,000 worlds |
| Live run | Runs on the arm, re-plans each lift from motor heat, compares each move with the sim | Code | [live.py](backend/qurie/live.py), [arm/guard.py](backend/qurie/arm/guard.py), [arm/sentinel.py](backend/qurie/arm/sentinel.py) | Stops at the stop temperature, under 10.5 V, after 3 missed replies, or 10° off the sim |
| Keeper | Commits each job to local Git twice and writes the memory pages | Code | [ledger.py](backend/qurie/ledger.py), [brain/](backend/qurie/brain) | A fix is marked held or failed only from a test result |

The model never writes a temperature, a test result or a prediction into the record. The real arm moves only after two clicks by a person: one to start heat calibration and one to start the run.

## Memory

Qurie keeps what it learns about each arm as a typed map of facts, saved as GBrain pages. A new task on the same arm starts from it, and code refuses a fix that already failed.

<img src="docs/memory-map.svg" alt="Memory map: a joint is part_of a robot; a job ran_on a robot and is for_task a task; a finding is about a joint and based_on a job; a fix answers a finding and is verified_by or refuted_by a job. Example: desk-arm, elbow_flex 5.66 K/W, task 200 g 10 a minute 60 min, tuning round 2, fix learning rounds 60 to 90 did not hold." width="100%">

<img src="docs/memory.svg" alt="Memory test, 4 stuck tasks with 10 tries each: raw logs used 49,383 input tokens a try and repeated a failed fix 0 of 40 times; typed evidence used 25,396 tokens and 9 of 40; no memory used 25,271 tokens and 14 of 40" width="100%">

Tries of one task are alike, so these are not 40 independent samples. The 1,000-world checks of the suggested fixes are not finished, because the cloud runs hit their spending limit.

## What to look at

- **A real hour on a real arm.** 60 minutes, 360 lifts, 39 °C at most.

  <img src="docs/result-shoulder.png" alt="Shoulder temperature on the real arm: with Qurie it ran 60 minutes and peaked at 39 °C; without Qurie it reached the 54 °C stop at 24.7 minutes" width="100%">

- **Heat is measured, not guessed.** Each motor's heating and cooling are fitted from the arm's own readings: [backend/qurie/heat/fit.py](backend/qurie/heat/fit.py).
- **Nothing reaches the arm without passing 1,000 worlds.** [backend/qurie/learn/gate.py](backend/qurie/learn/gate.py), and the run lock in [backend/qurie/server/session.py](backend/qurie/server/session.py).
- **The model cannot slip in numbers or repeat a failed fix.** [backend/qurie/brain/advise.py](backend/qurie/brain/advise.py) and [backend/qurie/crew/motion.py](backend/qurie/crew/motion.py).
- **Every lift is re-planned from measured temperatures.** [backend/qurie/live.py](backend/qurie/live.py).

## Run it

You need macOS on Apple silicon or Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/).

**With no robot.** Qurie uses a sim arm that answers like the real one.

```sh
git clone https://github.com/test-aitest/Qurie.git
cd Qurie
uv run qurie doctor
uv run qurie serve
```

`qurie serve` opens the app in your browser. Type a sentence and follow the screens. To let an agent read free-form sentences and propose motions, install Claude Code, Codex or Gemini CLI first. Without one, Qurie reads sentences like the example above and starts from a standard motion.

**With a real SO-101.**

1. Build the SO-101 follower arm the LeRobot way, with motor IDs 1 to 6.
2. Clamp it to the desk. Plug in its 12 V power and its USB cable.
3. Run `uv run qurie serve`. Qurie finds the arm, reads its 6 motors and walks you through bringing it in.
4. Put the weight in the gripper when it asks. The arm moves only when you click, so keep your hands away while it moves.

Learning runs on your own computer. A cloud GPU on Modal is optional. See [docs/usage.md](docs/usage.md) for agents and MCP, the cloud options, the settings and the full safety rules.

**Tests.** Run `uv run pytest -q` for the Python tests, then `bun install`, `bun run test` and `bun run e2e` in `web/` for the screens (the e2e tests drive Google Chrome against the sim arm).

## License

Qurie is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the fonts, libraries, robot images and logos from others.
