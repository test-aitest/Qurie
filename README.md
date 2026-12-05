<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/qurie-logo-white.svg">
  <img src="web/public/brand/qurie-logo-black.svg" alt="Qurie" height="64">
</picture>

# Qurie

Qurie lets a robot arm repeat a task for an hour without its motors overheating.

You type one sentence, like "Lift a 200 g weight 6 times a minute for an hour." Qurie works out a plan, tests it in a simulator, and only then runs it on the real arm. It runs on a Mac or Linux and works with the SO-101 arm (6 Feetech STS3215 motors), or with a sim arm if you have no robot.

A link to a hosted copy is shared on request.

## Why it matters

Small robot arms use cheap servo motors. Ask one to lift a weight again and again, and a motor gets hot. Then it gets weak or shuts itself off, often in the middle of the job. Today people guess: they slow the arm down or add rests and hope it is enough. Qurie measures how each motor heats and plans the work around it.

## How it works

<img src="docs/flow.svg" alt="Five steps: type one sentence, agree on the motion, heat calibration, learn in the sim and test in 1,000 worlds, run on the real arm" width="100%">

1. **Type one sentence.** Say the weight, how often and for how long.
2. **Agree on the motion.** An agent proposes a motion and plays it on a sim arm. If your words can mean two things, it shows choice A and choice B side by side. You pick one, ask for a change, or say yes.
3. **Heat calibration.** The arm repeats that motion with the weight until a motor gets near its limit, then folds and cools. Qurie measures how each of the 6 motors heats up and cools down.
4. **Learn in the sim.** A MuJoCo sim with that measured heat learns how fast to move and when to rest. Then the plan is tested in 1,000 new sim worlds, with rooms from 20 to 32 °C and different motors, weights and power supplies. At least 990 worlds must finish the whole task with no motor reaching the stop temperature.
5. **Run on the real arm.** Before each lift, Qurie reads the motor temperatures and picks the next lift from them. It compares every move with the sim and stops if something is off.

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

- Both did about the same number of lifts. Without Qurie the arm had to stop at 24.7 minutes and cool down before it could go on. With Qurie it ran the full hour and no one touched it.
- Qurie predicted the shoulder would warm by 12.3 °C over the hour. It warmed by 10.0 °C. The prediction was off by 1.3 °C on average and 2.3 °C at most. It guessed too hot, not too cool, which is the safe side.
- A harder motion, using the whole arm 20 times a minute, made the shoulder too weak to lift after 15.7 minutes without Qurie. A person had to hold the arm. Qurie refused that speed before moving, because the joints would have had to turn faster than the motors allow.
- A fairer test ran Qurie's own 6-a-minute path but without reading the temperatures. It stopped at 22.5 minutes because the power dropped, not because of heat. By then the elbow was at 49 °C and still rising. In [this chart](docs/result-same-plan.png), everything after 22.5 minutes is an estimate, not a measurement.

Limits: this is one arm, one weight and one run of each kind. In the fair test the run without Qurie started 3 to 4 °C warmer, because the room was warmer.

## The agent, and what code checks

The agent is a language model you already use: Claude Code, Codex, Gemini CLI, or Gemini on Vertex AI. It has three jobs. It reads your sentence into numbers. It proposes the motion, gives a reason for each angle, and asks A or B when your words allow two. When learning gets stuck or the 1,000-world test fails, it suggests one lighter task.

Code checks everything it says:

- **Numbers come from code.** Temperatures, test results and predictions are written by code. The model never writes a number into the record.
- **Motions are checked.** Code refuses a motion that is faster than the motors allow, or that takes the weight too close to the desk.
- **A fix counts only after it passes 1,000 worlds.** Each sentence of a fix must point to numbered evidence. Code throws out a fix that asks for more than you did, or repeats one that already failed.
- **The real arm moves only after two clicks by a person:** one to start heat calibration and one to start the run. The run stays locked until the plan passes the 1,000-world test.
- **The prediction is sealed first.** It is saved with its sha256 and committed to a local Git history before the run starts, so it cannot be changed afterwards.
- **A watchdog can stop the arm** at the stop temperature, below 10.5 V, after 3 missed replies, or when a joint is 10° away from the sim.

## Memory

Qurie keeps what it learns about each arm as a small map of facts. Each fact has a type: arm, motor, task, run, finding or fix, and the facts link to each other. They are kept as GBrain pages. A new task on the same arm starts from what worked before, and a fix that failed is not offered again.

<img src="docs/memory.svg" alt="Memory test: raw logs used 49,383 input tokens and repeated a failed fix 0 of 40 times; the typed evidence bundle used 25,396 tokens and repeated 9 of 40; no memory used 25,271 tokens and repeated 14 of 40" width="100%">

In a test, the same model got 4 stuck tasks, 10 tries each, with three kinds of memory. Raw log files stopped it from repeating a failed fix (0 of 40) but cost about twice the tokens. The typed evidence bundle did not help much yet (9 of 40, against 14 of 40 with no memory). It reads only fixes that are settled, and that day's fixes were not settled yet. The next step is to let it read pass and fail results from the run pages too. We could not finish checking these fixes in 1,000 worlds, because the cloud runs hit their spending limit.

## What to look at

- **A real hour on a real arm.** 60 minutes, 360 lifts, 39 °C at most: [chart](docs/result-shoulder.png).
- **Heat is measured, not guessed.** Each motor's heating and cooling are fitted from the arm's own readings: [src/soak/heat/fit.py](src/soak/heat/fit.py).
- **Nothing reaches the arm without passing 1,000 worlds.** [src/soak/learn/gate.py](src/soak/learn/gate.py), and the run lock in [src/soak/server/session.py](src/soak/server/session.py).
- **The model cannot slip in numbers or repeat a failed fix.** [src/soak/brain/advise.py](src/soak/brain/advise.py) and [src/soak/crew/motion.py](src/soak/crew/motion.py).
- **Every lift is re-planned from measured temperatures.** [src/soak/live.py](src/soak/live.py).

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

## License

Qurie is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the fonts, libraries, robot images and logos from others.
