import { describe, expect, test } from 'bun:test'
import { aiModel, armChip, budget, cloudPastStatus, cloudTaskStatus, duration, money, robotLine, simulator, type Usage } from '../src/home'
import type { PastJob } from '../src/nav'
import type { Snapshot } from '../src/types'

const SO101 = { id: 'so101', name: 'SO-101 follower', motor: 'STS3215', commit: 'abc', license: 'Apache-2.0' }

const USAGE: Usage = {
  budget_usd: 5,
  used_usd: 1.4108,
  used_s: 1860,
  left_usd: 3.5892,
  task_usd: 1.4108,
  task_s: 1860,
  gpu: 'L40S',
  cpus: 32,
  learn_cpus: 4,
  learn_usd_hour: 1.99,
  check_usd_hour: 4.5408,
}

function snap(stage: Snapshot['stage'], learn: Partial<Snapshot['learn']> = {}, gate: Partial<Snapshot['gate']> = {}): Snapshot {
  return {
    stage,
    error: '',
    cert: null,
    learn: { progress: 0, iteration: 0, of: 0, tests: [], paused: '', finished: false, elapsed_s: 0, per_iteration_s: 0, round_sim_s: 0, where: 'gpu', worlds: 8192, ...learn },
    gate: { done: 0, of: 0, share: 0, result: null, prediction: null, sha256: '', commit: '', ...gate },
  } as Snapshot
}

function past(patch: Partial<PastJob>): PastJob {
  return { job: 'old00001', request: 'Lift a 200 g weight.', cube_g: 200, minutes: 60, at: 0, heat: true, sim: null, run: null, ...patch }
}

describe('the Home on the Qurie server', () => {
  test('the box says the arm is in the sim, never that no USB arm was found', () => {
    expect(armChip('cloud', false, false)).toBe('SO-101 in the sim')
    expect(armChip('cloud', true, true)).toBe('SO-101 in the sim')
  })

  test('on a Mac the box still says what it found on USB', () => {
    expect(armChip('mac', false, false)).toBe('Sim arm, no USB arm found')
    expect(armChip('mac', false, true)).toBe('SO-101 on USB')
    expect(armChip('mac', true, true)).toBe('desk-arm · SO-101')
  })

  test('the side names the saved robot and says it is in the sim', () => {
    expect(robotLine('cloud', SO101, 'none')).toEqual({ name: 'SO-101', arm: 'In the sim' })
    expect(robotLine('cloud', null, 'none')).toEqual({ name: 'No robot yet', arm: 'In the sim' })
    expect(robotLine('mac', SO101, 'real')).toEqual({ name: 'desk-arm', arm: 'SO-101 on USB' })
    expect(robotLine('mac', null, 'none')).toEqual({ name: 'No robot yet', arm: 'Not connected' })
  })

  test('the budget shows what is left in money and in time, out of $5.00', () => {
    const { used, ...shown } = budget(USAGE)
    expect(used).toBeCloseTo(28.216, 3)
    expect(shown).toEqual({
      left: '$3.59',
      of: 'left of $5.00',
      label: '$1.41 of $5.00 used',
      rows: [
        ['Used', '31 min · $1.41'],
        ['One task, learn and check', 'about 31 min · $1.41'],
        ['Left', 'about 2 tasks · 1 h 19 min'],
      ],
      note: 'Billed by the second: L40S GPU with 4 CPUs $1.99 an hour to learn, 32 CPUs $4.54 an hour to check. The Qurie server is always on and is not counted here.',
    })
  })

  test('a used up budget shows nothing left and a full bar', () => {
    const shown = budget({ ...USAGE, used_usd: 5.0021, used_s: 9050, left_usd: 0 })
    expect(shown.left).toBe('$0.00')
    expect(shown.used).toBe(100)
    expect(shown.label).toBe('$5.00 of $5.00 used')
    expect(shown.rows).toEqual([
      ['Used', '2 h 31 min · $5.00'],
      ['One task, learn and check', 'about 31 min · $1.41'],
      ['Left', 'None'],
    ])
  })

  test('no free credit shows nothing left and a full bar, never a broken one', () => {
    const shown = budget({ ...USAGE, budget_usd: 0, used_usd: 0, used_s: 0, left_usd: 0 })
    expect(shown.used).toBe(100)
    expect(shown.left).toBe('$0.00')
    expect(shown.of).toBe('left of $0.00')
    expect(shown.label).toBe('$0.00 of $0.00 used')
    expect(shown.rows.at(-1)).toEqual(['Left', 'None'])
  })

  test('less than one task left says so and how much time it buys', () => {
    const shown = budget({ ...USAGE, used_usd: 4.2, used_s: 5400, left_usd: 0.8 })
    expect(shown.rows).toEqual([
      ['Used', '1 h 30 min · $4.20'],
      ['One task, learn and check', 'about 31 min · $1.41'],
      ['Left', 'under 1 task · 18 min'],
    ])
    expect(budget({ ...USAGE, used_usd: 0, used_s: 0, left_usd: 5 }).rows).toEqual([
      ['Used', '0 min · $0.00'],
      ['One task, learn and check', 'about 31 min · $1.41'],
      ['Left', 'about 3 tasks · 1 h 50 min'],
    ])
  })

  test('each connection on the server says what is real and what is coming soon', () => {
    expect(simulator({ name: 'MuJoCo', status: 'ok', detail: '4.1, the physics sim' })).toEqual({
      label: 'MuJoCo',
      logo: '/mujoco.svg',
      detail: 'MuJoCo 4.1 · Isaac Sim soon',
      options: [
        { name: 'MuJoCo', logo: '/mujoco.svg', soon: false },
        { name: 'Isaac Sim', logo: '/logos/nvidia.svg', soon: true },
      ],
    })
    expect(simulator({ name: 'MuJoCo', status: 'fail', detail: '3.2, needs 4.1 or later' }).detail).toBe('3.2, needs 4.1 or later')
    expect(simulator(undefined).detail).toBe('Checking')
    expect(aiModel({ name: 'Reading', status: 'ok', detail: 'Gemini' })).toEqual({
      label: 'Gemini',
      logo: '/logos/gemini.svg',
      detail: 'Claude, Codex coming soon',
      options: [
        { name: 'Gemini', logo: '/logos/gemini.svg', soon: false },
        { name: 'Claude', logo: '/logos/claude.svg', soon: true },
        { name: 'Codex', logo: '/logos/codex.svg', soon: true },
      ],
    })
    expect(aiModel({ name: 'Reading', status: 'ok', detail: 'Claude' }).options.map((item) => [item.name, item.soon])).toEqual([
      ['Claude', false],
      ['Gemini', true],
      ['Codex', true],
    ])
    expect(aiModel({ name: 'Reading', status: 'ok', detail: 'Qurie' })).toMatchObject({ label: 'None', logo: null, detail: 'Qurie reads set phrases itself' })
    expect(aiModel({ name: 'Reading', status: 'warn', detail: 'No agent found' })).toMatchObject({ label: 'None', detail: 'No agent found' })
  })

  test('money has cents and time reads in hours and minutes', () => {
    expect(money(5)).toBe('$5.00')
    expect(money(1.41079)).toBe('$1.41')
    expect(money(4.5408)).toBe('$4.54')
    expect(money(1234.5)).toBe('$1,234.50')
    expect(duration(0)).toBe('0 min')
    expect(duration(31.4)).toBe('31 min')
    expect(duration(60)).toBe('1 h')
    expect(duration(78.9)).toBe('1 h 19 min')
    expect(duration(-3)).toBe('0 min')
  })

  test('the side says what the open task is doing, from what Qurie already knows', () => {
    expect(cloudTaskStatus(snap('learn', { progress: 0.41, iteration: 41, of: 100, per_iteration_s: 7.6 }))).toEqual({ text: 'Learning now · 41% · 12 min left', tone: 'live' })
    expect(cloudTaskStatus(snap('learn', { progress: 0.02 }))).toEqual({ text: 'Learning now · 2%', tone: 'live' })
    expect(cloudTaskStatus(snap('learn', { progress: 1, finished: true }, { of: 1000, done: 250, share: 0.4 }))).toEqual({ text: 'Checking in 1,000 worlds · 40%', tone: 'live' })
    expect(cloudTaskStatus(snap('learn', { progress: 0.6, paused: 'Your $5.00 of cloud time is used up.' }))).toEqual({ text: 'Paused · 60%', tone: 'idle' })
    expect(cloudTaskStatus(snap('learn', { progress: 1, finished: true, paused: 'Stopped by you' }, { of: 1000, share: 0.3 }))).toEqual({ text: 'Paused · 100%', tone: 'idle' })
    const result = { held: 998, of: 1000, stopped: 1, missed: 1, peak_c: 55, hottest_room_c: 30, hottest_peak_c: 56, passed: true, seconds: 540 }
    expect(cloudTaskStatus(snap('ready', { finished: true }, { result }))).toEqual({ text: 'Passed · 998 of 1,000', tone: 'ok' })
    expect(cloudTaskStatus(snap('ready', { finished: true }, { result: { ...result, held: 912, passed: false } }))).toEqual({ text: 'Did not pass · 912 of 1,000', tone: 'warn' })
    expect(cloudTaskStatus(snap('test'))).toEqual({ text: 'Heat calibration', tone: 'live' })
    expect(cloudTaskStatus({ ...snap('learn', { progress: 0.4 }), error: 'Boom' })).toEqual({ text: 'Failed', tone: 'warn' })
  })

  test('earlier tasks say how many worlds held, or how far they got', () => {
    expect(cloudPastStatus(past({ sim: true, held: 998, of: 1000 }))).toEqual({ text: 'Passed · 998 of 1,000', tone: 'ok' })
    expect(cloudPastStatus(past({ sim: false, held: 912, of: 1000 }))).toEqual({ text: 'Did not pass · 912 of 1,000', tone: 'warn' })
    expect(cloudPastStatus(past({ heat: null }))).toEqual({ text: 'Planned', tone: 'idle' })
    expect(cloudPastStatus(past({ sim: true }))).toEqual({ text: 'Passed in the sim', tone: 'ok' })
  })
})
