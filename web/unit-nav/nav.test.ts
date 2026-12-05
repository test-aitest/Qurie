import { expect, test } from 'bun:test'
import { isBusy, type PastJob, pastStatus, taskStatus, taskTitle, viewOf, when } from '../src/nav'
import type { Snapshot } from '../src/types'

function snap(patch: Partial<Snapshot> & { learnPatch?: Partial<Snapshot['learn']> }): Snapshot {
  const { learnPatch, ...rest } = patch
  return {
    job: 'abcd1234',
    stage: 'plan',
    path: [],
    connected: false,
    pose_deg: null,
    arm: { mode: 'sim', speed: 30 },
    robot: null,
    request: 'Lift a 200 g weight 6 times a minute for an hour.',
    spec: { cube_g: 200, lift_cm: 10, per_minute: 6, minutes: 60, stop_at_c: 60, cuts_at_c: 70 },
    crew: { steps: [], done: false, worked_s: 0 },
    heat_plan: null,
    test: null,
    cert: null,
    learn: { progress: 0, iteration: 0, of: 0, tests: [], paused: '', finished: false, elapsed_s: 0, per_iteration_s: 0, round_sim_s: 0, ...learnPatch },
    gate: { done: 0, of: 0, result: null, prediction: null, sha256: '', commit: '' },
    live: null,
    error: '',
    ...rest,
  } as Snapshot
}

function past(patch: Partial<PastJob>): PastJob {
  return { job: 'old00001', request: 'Lift a 250 g weight.', cube_g: 250, minutes: 120, at: 0, heat: null, sim: null, run: null, ...patch }
}

test('the hash picks the view, anything else is the task', () => {
  expect(viewOf('#home')).toBe('home')
  expect(viewOf('#robots')).toBe('robots')
  expect(viewOf('#task')).toBe('task')
  expect(viewOf('')).toBe('task')
  expect(viewOf('#t=secret')).toBe('task')
})

test('a task is titled by its weight and time, or by the sentence before it is read', () => {
  expect(taskTitle({ cube_g: 200, minutes: 60 }, 'x')).toBe('Lift 200 g for an hour')
  expect(taskTitle({ cube_g: 250, minutes: 120 }, 'x')).toBe('Lift 250 g for 2 hours')
  expect(taskTitle({ cube_g: 200, minutes: 10 }, 'x')).toBe('Lift 200 g for 10 min')
  expect(taskTitle({ cube_g: 200, minutes: 90 }, 'x')).toBe('Lift 200 g for 90 min')
  expect(taskTitle(null, 'Lift a cube.')).toBe('Lift a cube.')
})

test('the task is busy only while the heat test, learning or the run is going', () => {
  expect(isBusy(snap({ stage: 'test' }))).toBe(true)
  expect(isBusy(snap({ stage: 'learn' }))).toBe(true)
  expect(isBusy(snap({ stage: 'live' }))).toBe(true)
  expect(isBusy(snap({ stage: 'learn', learnPatch: { paused: 'Stopped by you' } }))).toBe(false)
  for (const stage of ['home', 'plan', 'tstopped', 'cert', 'ready', 'stopped', 'done'] as const) expect(isBusy(snap({ stage }))).toBe(false)
})

test('the open task says where it is in a few words', () => {
  expect(taskStatus(snap({ stage: 'pick' }))).toEqual({ text: 'Setting up', tone: 'live' })
  expect(taskStatus(snap({ stage: 'mirror' }))).toEqual({ text: 'Setting up', tone: 'live' })
  expect(taskStatus(snap({ stage: 'plan' }))).toEqual({ text: 'Planning', tone: 'live' })
  expect(taskStatus(snap({ stage: 'test' }))).toEqual({ text: 'Heat calibration', tone: 'live' })
  expect(taskStatus(snap({ stage: 'tstopped' }))).toEqual({ text: 'Heat calibration stopped', tone: 'idle' })
  expect(taskStatus(snap({ stage: 'cert', cert: { passed: true } as Snapshot['cert'] }))).toEqual({ text: 'Heat calibrated', tone: 'ok' })
  expect(taskStatus(snap({ stage: 'cert', cert: { passed: false } as Snapshot['cert'] }))).toEqual({ text: 'Heat calibration failed', tone: 'warn' })
  expect(taskStatus(snap({ stage: 'learn', learnPatch: { progress: 0.414 } }))).toEqual({ text: 'Learning · 41%', tone: 'live' })
  expect(taskStatus(snap({ stage: 'learn', learnPatch: { progress: 0.414, paused: 'Stopped by you' } }))).toEqual({ text: 'Paused · 41%', tone: 'idle' })
  expect(taskStatus(snap({ stage: 'learn', learnPatch: { progress: 1, finished: true } }))).toEqual({ text: 'Trying it in the sim', tone: 'live' })
  expect(taskStatus(snap({ stage: 'ready' }))).toEqual({ text: 'Ready to run', tone: 'ok' })
  expect(taskStatus(snap({ stage: 'live' }))).toEqual({ text: 'Running on the arm', tone: 'live' })
  expect(taskStatus(snap({ stage: 'stopped' }))).toEqual({ text: 'Stopped', tone: 'idle' })
  expect(taskStatus(snap({ stage: 'done' }))).toEqual({ text: 'Finished', tone: 'ok' })
  expect(taskStatus(snap({ stage: 'plan', error: 'I could not read it' }))).toEqual({ text: 'Failed', tone: 'warn' })
})

test('the status words never repeat a sentence the chat shows', () => {
  const chat = ['Heat calibration passed', 'Paused, waiting for you', 'Prediction saved before the run', 'Arm folded, motors off']
  const words = [
    ...(['pick', 'plan', 'test', 'tstopped', 'ready', 'live', 'stopped', 'done'] as const).map((stage) => taskStatus(snap({ stage })).text),
    taskStatus(snap({ stage: 'cert', cert: { passed: true } as Snapshot['cert'] })).text,
    pastStatus(past({ heat: true })).text,
  ]
  for (const word of words) for (const line of chat) expect(word.toLowerCase().includes(line.toLowerCase())).toBe(false)
})

test('an earlier job says how far it got', () => {
  expect(pastStatus(past({}))).toEqual({ text: 'Planned', tone: 'idle' })
  expect(pastStatus(past({ heat: true }))).toEqual({ text: 'Heat calibrated', tone: 'idle' })
  expect(pastStatus(past({ heat: false }))).toEqual({ text: 'Heat calibration failed', tone: 'warn' })
  expect(pastStatus(past({ heat: true, sim: true }))).toEqual({ text: 'Passed in the sim', tone: 'ok' })
  expect(pastStatus(past({ heat: true, sim: false }))).toEqual({ text: 'Failed in the sim', tone: 'warn' })
  expect(pastStatus(past({ heat: true, sim: true, run: { arm: 'sim', finished: true } }))).toEqual({ text: 'Finished on the sim arm', tone: 'ok' })
  expect(pastStatus(past({ heat: true, sim: true, run: { arm: 'real', finished: true } }))).toEqual({ text: 'Finished on your arm', tone: 'ok' })
  expect(pastStatus(past({ heat: true, sim: true, run: { arm: 'real', finished: false } }))).toEqual({ text: 'Stopped on your arm', tone: 'warn' })
})

test('the day reads today, yesterday or the date', () => {
  const now = new Date(2026, 11, 4, 9, 30)
  expect(when(new Date(2026, 11, 4, 0, 5).getTime() / 1000, now)).toBe('today')
  expect(when(new Date(2026, 11, 3, 23, 50).getTime() / 1000, now)).toBe('yesterday')
  expect(when(new Date(2026, 11, 1, 12, 0).getTime() / 1000, now)).toBe('Dec 1')
  expect(when(new Date(2025, 10, 30, 12, 0).getTime() / 1000, now)).toBe('Nov 30, 2025')
})
