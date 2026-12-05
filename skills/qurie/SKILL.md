---
name: qurie
description: Drive Qurie, which turns one sentence into a robot arm task that runs for an hour without overheating. It measures how the motors heat, learns in a heat-aware MuJoCo sim, proves the plan in 1,000 sim worlds and runs it on the arm. Use when someone wants their SO-101 arm, or the sim arm, to repeat a lift or carry for a long time without the motors overheating.
---

# Qurie

Qurie runs on this computer with `qurie serve` and shows its screens in the browser. The person watches the screens. You drive the same session from the shell, and the screens follow.

Run the commands with `uv run` from the Qurie folder if `qurie` is not on PATH.

## Steps

1. `qurie status` shows what Qurie is doing. Its last line starts with `Next:` and says what to do.
2. `qurie task "Lift a 200 g weight 6 times a minute for an hour." --wait` reads the task and proposes one motion for it, played on the sim arm. One sentence with the weight, how often and how long. A sentence that says carry, or back and forth, carries the weight held in the gripper instead of lifting it. When the sentence is too vague to pick a motion, Qurie asks for a short video instead; the person sends it in the Qurie screens.
   Show the proposal to the person. When it asks a question, `qurie motion choose <choice> --wait` answers it with their pick. `qurie motion change "<what to change>" --wait` revises the motion, and `qurie motion ok --wait` fixes it once they say yes and plans heat calibration with it. Learning then changes only the speed and the rests.
3. `qurie heat --wait` runs heat calibration: the arm repeats the agreed motion with the weight until a motor reaches the stop temperature, then folds and cools while Qurie measures how all 6 motors heat and cool. About two minutes on the sim arm. If a real arm's heat values were measured in the last 7 days, Qurie reuses them instead.
4. When heat calibration passes, learning starts by itself. It runs in rounds: each round learns, checks the result in a realistic sim and changes one setting, until the result stops getting better or the task's budget is used. When it is learned, Qurie tests the best round in 1,000 new sim worlds and seals a prediction for the shoulder. `qurie learn --wait` waits until that is done or learning pauses.
5. If learning stalls or the 1,000-world check fails, `qurie status` shows a lighter task Qurie suggests, with its sources. Its `Next:` line names the command that learns and checks it.
6. `qurie run --wait` runs the learned task on the arm. Each cycle it plans the next move from the motor temperatures it just measured. Qurie compares every move with the sim and stops by itself at the stop temperature, under 10.5 V, if a motor stops answering, or 10° off the sim.
7. `qurie stop` stops heat calibration, the learning or the run and holds the arm. `qurie resume` picks it up again. `qurie fold --wait` folds a stopped arm and turns the motors off.
8. `qurie status --json` prints the whole state.

To learn with no computer attached, `qurie away start "<task>"` learns in the cloud from the arm's saved record, and `qurie away fetch` brings the plan back once it is done.

## Before moving any new hardware

Answer each of these before the first move, from the hardware's own records or by reading it while it stays still:

1. What is it: the model, the motors and how each one is addressed.
2. Where are its limits, and which way does each joint face: the range of every joint and the sign of a positive move.
3. How much it lags between a command and the move. Any check that compares commanded and measured angles must allow for it.
4. What stop and off do: does it hold where it is, and does it fall when the motors turn off?
5. Where it rests and how it gets back there without touching the desk.
6. Its heat and current limits: where each motor cuts out and what it draws.
7. A load changes the collision shape. Anything held or taped on moves with the arm and needs room too.

What the SO-101 showed:

- A speed of 0 means full speed, not stopped.
- The servos lag 0.12–0.20 s behind the command, which tripped a 10° check at 0.3 s.
- The rest pose was recorded in three places. Keep one.
- The wrist roll has no hard stop.
- A static hold draws about 0 A.
- Powered idle heated the motors only 0 to +3 °C over 20 min.
- A taped weight with a pick motion came within 0.5 cm of the desk.

## Rules

- A real arm moves only after the person says yes and the arm is clamped to the desk. When `qurie status` says `Your arm`, ask before `qurie heat` and before `qurie run`.
- If Qurie is not running, ask the person to start it with `qurie serve`.
- Quote the numbers Qurie prints. Do not round them or fill in numbers it did not print.

## MCP

`qurie mcp` serves the same session over MCP on stdio, with the tools `qurie_status`, `qurie_task`, `qurie_motion_choose`, `qurie_motion_change`, `qurie_motion_ok`, `qurie_heat_test`, `qurie_learn`, `qurie_try_fix`, `qurie_memory`, `qurie_run`, `qurie_fold`, `qurie_stop` and `qurie_resume`. `qurie_memory` tells what Qurie remembers about this arm.

- Claude Code: `claude mcp add qurie -- uv run --directory /path/to/qurie qurie mcp`
- Codex: `codex mcp add qurie -- uv run --directory /path/to/qurie qurie mcp`
