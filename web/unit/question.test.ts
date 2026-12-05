import { describe, expect, test } from 'bun:test'
import { canAgree, choiceChip, choiceDetail, choiceLoops, choiceTitle, leftLine, MAX_CHOICES, openQuestion } from '../src/motion'
import type { Motion, MotionChoice, Snapshot } from '../src/types'

const PATH = { joints: [[0, 0, 0, 0, 0, 0.3], [0, 0.1, 0, 0, 0, 0.3]], cubes: [[0.1, 0, 0.5], [0.2, 0, 0.4]], frame_s: 0.065, seconds: 3.06, start: [], end: [], lifted: true, carry: true }

function choice(id: string, label: string, path: MotionChoice['path'] = PATH): MotionChoice {
  return { id, label, values: { kind: 'swing', shoulder_deg: 60, elbow_deg: 30, wrist_deg: -30, every_s: 3 }, summary: `Summary ${id}`, path }
}

const TIPS = choice('1', 'Tips with the arm: the wrist only undoes the elbow, so the weight tips up at the top')
const LEVEL = choice('2', 'Stays level: the wrist turns back, so the gripper keeps its starting angle')

function motion(patch: Partial<Motion> = {}): Motion {
  return {
    state: 'proposed',
    ask: '',
    by: 'Qurie',
    model: '',
    values: { kind: 'swing', shoulder_deg: 60, elbow_deg: 30, wrist_deg: -30, every_s: 3 },
    summary: 'Swing the weight forward from upright',
    how: 'Our arm swings from the shoulder',
    why: {},
    labels: {},
    asked: '',
    note: '',
    video: null,
    measured: null,
    path: PATH,
    question: { text: 'At the top of the swing, should the weight tip up with the arm, or stay about level?', choices: [TIPS, LEVEL] },
    left: 0,
    ...patch,
  }
}

function snapshot(stage: Snapshot['stage'], shown: Motion | null): Snapshot {
  return { stage, motion: shown } as unknown as Snapshot
}

describe('open questions about the motion', () => {
  test('a proposed motion with two or more choices has an open question and no Yes', () => {
    expect(openQuestion(motion())?.choices.map((c) => c.id)).toEqual(['1', '2'])
    expect(canAgree(motion())).toBe(false)
  })

  test('Yes comes back when nothing is open', () => {
    expect(openQuestion(motion({ question: null }))).toBeNull()
    expect(canAgree(motion({ question: null }))).toBe(true)
    expect(canAgree(motion({ question: undefined, left: undefined }))).toBe(true)
    expect(canAgree(motion({ question: null, state: 'thinking' }))).toBe(false)
  })

  test('a question with one choice, or a motion that is not proposed, is not asked', () => {
    expect(openQuestion(motion({ question: { text: 'Which?', choices: [TIPS] } }))).toBeNull()
    expect(openQuestion(motion({ state: 'thinking' }))).toBeNull()
    expect(openQuestion(null)).toBeNull()
  })

  test('at most three choices are shown', () => {
    const many = motion({ question: { text: 'Which?', choices: ['1', '2', '3', '4'].map((id) => choice(id, `Choice ${id}`)) } })
    expect(openQuestion(many)?.choices).toHaveLength(MAX_CHOICES)
  })

  test('a choice label splits into a title and a detail', () => {
    expect(choiceTitle(TIPS)).toBe('Tips with the arm')
    expect(choiceDetail(TIPS)).toBe('the wrist only undoes the elbow, so the weight tips up at the top')
    expect(choiceTitle({ label: 'Faster' })).toBe('Faster')
    expect(choiceDetail({ label: 'Faster' })).toBe('')
    expect(choiceChip(LEVEL)).toBe('2 · Stays level')
  })

  test('the line about more questions counts what waits after this one', () => {
    expect(leftLine(motion({ left: 0 }))).toBe('')
    expect(leftLine(motion({ left: 1 }))).toBe('1 more question after this')
    expect(leftLine(motion({ left: 2 }))).toBe('2 more questions after this')
    expect(leftLine(motion({ left: 2, question: null }))).toBe('')
  })

  test('each choice loops its own path side by side during the motion stage', () => {
    const loops = choiceLoops(snapshot('motion', motion()))
    expect(loops.map((loop) => loop.chip)).toEqual(['1 · Tips with the arm', '2 · Stays level'])
    expect(loops[0].loop).toEqual({ joints: PATH.joints, cubes: PATH.cubes, frame_s: PATH.frame_s, load: true })
  })

  test('without two playable choices the single proposal keeps looping', () => {
    expect(choiceLoops(snapshot('plan', motion()))).toEqual([])
    expect(choiceLoops(snapshot('motion', motion({ question: null })))).toEqual([])
    expect(choiceLoops(snapshot('motion', motion({ question: { text: 'Which?', choices: [TIPS, choice('2', 'Level', null)] } })))).toEqual([])
  })
})
