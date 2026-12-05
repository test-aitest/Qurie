import { describe, expect, test } from 'bun:test'
import { agreeNote, loopChip, questionIntro, useLabel, weightRow } from '../src/motion'
import type { Motion, MotionChoice, Snapshot } from '../src/types'

const PATH = { joints: [[0, 0, 0, 0, 0, 0.3], [0, 0.1, 0, 0, 0, 0.3]], cubes: [[0.1, 0, 0.5], [0.2, 0, 0.4]], frame_s: 0.065, seconds: 3.06, start: [], end: [], lifted: true, carry: true }
const SWING = { kind: 'swing' as const, shoulder_deg: 60, elbow_deg: 30, wrist_deg: -30, every_s: 3 }

function choice(id: string, label: string): MotionChoice {
  return { id, label, values: SWING, summary: `Summary ${id}`, path: PATH }
}

function motion(patch: Partial<Motion> = {}): Motion {
  return {
    state: 'proposed',
    ask: '',
    by: 'Claude',
    model: '',
    values: SWING,
    summary: '',
    how: '',
    why: {},
    labels: {},
    asked: '',
    note: '',
    video: null,
    measured: null,
    path: PATH,
    question: null,
    left: 0,
    ...patch,
  }
}

function snap(stage: Snapshot['stage'], shown: Motion | null, grams = 200): Snapshot {
  return { stage, motion: shown, spec: { cube_g: grams } } as unknown as Snapshot
}

describe('the screens follow the motion design', () => {
  test('the sim chip says what is playing', () => {
    const asked = { text: 'At the top of the lift?', choices: [choice('A', 'Tips up: follows'), choice('B', 'Stays level: turns back')] }
    expect(loopChip(snap('motion', motion({ question: asked })))).toBe('Two candidates · playing')
    expect(loopChip(snap('motion', motion()))).toBe('Proposed motion · playing')
    expect(loopChip(snap('motion', motion({ state: 'ask', path: null })))).toBe('At rest · waiting for a motion')
    expect(loopChip(snap('plan', motion()))).toBe('')
  })

  test('candidates are picked with Use A and Use B', () => {
    expect(useLabel({ id: 'A' })).toBe('Use A')
    expect(useLabel({ id: 'B' })).toBe('Use B')
  })

  test('the question says what the input did not settle', () => {
    expect(questionIntro(motion({ video: { id: 'video-1.mov', name: 'a.mov', duration_s: 13 } }))).toBe('I can copy most of your motion. One thing the video doesn’t settle:')
    expect(questionIntro(motion())).toBe('One thing your words don’t settle:')
  })

  test('the proposal says what stays fixed and shows the weight', () => {
    expect(agreeNote(motion())).toContain('the start and top poses stay the same on every lift')
    expect(agreeNote(motion({ values: { kind: 'lift', reach_cm: 24, height_cm: 1.6, lift_cm: 10, wrist_deg: 28.6 } }))).toContain('where it grabs and how far it lifts stay the same')
    expect(weightRow(snap('motion', motion()))).toEqual({ key: 'weight', label: 'Weight', value: '200 g', why: 'As you asked.' })
    expect(weightRow(snap('motion', motion(), 0))).toBeNull()
  })
})
