import { describe, expect, test } from 'bun:test'
import {
  chipText,
  composerHint,
  composerMode,
  loopChip,
  loopFrame,
  loopOf,
  MAX_VIDEO_BYTES,
  measuredLine,
  motionPayload,
  NEED_WORDS,
  sendProblem,
  thinkingLine,
  valueRows,
  valueText,
  VIDEO_SIZE_HINT,
  VIDEO_TYPE_HINT,
  videoClock,
  videoProblem,
  videoType,
} from '../src/motion'
import { taskStatus } from '../src/nav'
import type { Motion, Snapshot } from '../src/types'

const PATH = { joints: [[0, 0, 0, 0, 0, 0.3], [0, 0.1, 0, 0, 0, 0.3], [0, 0.2, 0, 0, 0, 0.3]], cubes: [[0.1, 0, 0.5], [0.2, 0, 0.4], [0.3, 0, 0.3]], frame_s: 0.065, seconds: 7.36, start: [], end: [], lifted: true, carry: true }

function motion(patch: Partial<Motion> = {}): Motion {
  return {
    state: 'proposed',
    ask: '',
    by: 'Claude',
    model: 'claude',
    values: { kind: 'swing', shoulder_deg: 60, elbow_deg: 30, wrist_deg: -30, every_s: 3 },
    summary: 'Swing the bag forward and up every 3 s',
    how: 'The shoulder does most of the work',
    why: { shoulder_deg: 'The arm goes from the table to head height', every_s: 'Lifts at 1.1, 4.5 and 7.4 s' },
    labels: { shoulder_deg: 'Shoulder swing' },
    asked: '',
    note: '',
    video: null,
    measured: null,
    path: PATH,
    ...patch,
  }
}

function snap(stage: Snapshot['stage'], patch: Partial<Snapshot> = {}): Snapshot {
  return { stage, error: '', motion: motion(), ...patch } as Snapshot
}

describe('video files', () => {
  test('mp4 and mov types pass as they are', () => {
    expect(videoType({ name: 'a.mp4', type: 'video/mp4' })).toBe('video/mp4')
    expect(videoType({ name: 'IMG_0011 3.MOV', type: 'video/quicktime' })).toBe('video/quicktime')
  })

  test('an empty or loose type is read from the name', () => {
    expect(videoType({ name: 'IMG_0011 3.MOV', type: '' })).toBe('video/quicktime')
    expect(videoType({ name: 'clip.m4v', type: 'video/x-m4v' })).toBe('video/mp4')
    expect(videoType({ name: 'clip.MP4', type: 'application/octet-stream' })).toBe('video/mp4')
  })

  test('other files are refused', () => {
    expect(videoType({ name: 'clip.webm', type: 'video/webm' })).toBeNull()
    expect(videoType({ name: 'notes.txt', type: '' })).toBeNull()
    expect(videoType({ name: 'mov', type: '' })).toBeNull()
    expect(videoProblem({ name: 'photo.jpg', type: 'image/jpeg', size: 10 })).toBe(VIDEO_TYPE_HINT)
  })

  test('a video over 200 MB is refused before it is sent', () => {
    expect(videoProblem({ name: 'a.mov', type: 'video/quicktime', size: MAX_VIDEO_BYTES + 1 })).toBe(VIDEO_SIZE_HINT)
    expect(videoProblem({ name: 'a.mov', type: 'video/quicktime', size: MAX_VIDEO_BYTES })).toBe('')
  })

  test('the chip shows the name and the length like 0:13', () => {
    expect(videoClock(13.2)).toBe('0:13')
    expect(videoClock(65)).toBe('1:05')
    expect(videoClock(null)).toBe('')
    expect(videoClock(Number.NaN)).toBe('')
    expect(chipText('IMG_0011 3.MOV', 13.2)).toBe('IMG_0011 3.MOV · 0:13')
    expect(chipText('IMG_0011 3.MOV', null)).toBe('IMG_0011 3.MOV')
  })
})

describe('sending', () => {
  test('words are needed with a video, and something is needed without one', () => {
    expect(sendProblem('', true)).toBe(NEED_WORDS)
    expect(sendProblem('  ', false)).toBe('Type what the robot should do, like the example below')
    expect(sendProblem('Do a motion like this video with the 200 g weight', true)).toBe('')
  })

  test('a change carries only what was given', () => {
    expect(motionPayload('  raise the shoulder higher ', null)).toEqual({ text: 'raise the shoulder higher' })
    expect(motionPayload('', 'video-1a2b3c4d.mov')).toEqual({ video: 'video-1a2b3c4d.mov' })
    expect(motionPayload('like this', 'video-1a2b3c4d.mov')).toEqual({ text: 'like this', video: 'video-1a2b3c4d.mov' })
    expect(motionPayload(' ', null)).toBeNull()
  })

  test('the composer opens only while the motion is being agreed', () => {
    expect(composerMode(snap('plan'))).toBe('off')
    expect(composerMode(snap('motion', { error: 'Failed' }))).toBe('off')
    expect(composerMode(snap('motion', { motion: motion({ state: 'thinking' }) }))).toBe('wait')
    expect(composerMode(snap('motion', { motion: null }))).toBe('wait')
    expect(composerMode(snap('motion', { motion: motion({ state: 'ask' }) }))).toBe('motion')
    expect(composerMode(snap('motion'))).toBe('motion')
  })

  test('the composer hint fits the question', () => {
    expect(composerHint(snap('motion', { motion: motion({ state: 'ask' }) }))).toBe('Add a video, or say the motion in words')
    expect(composerHint(snap('motion'))).toBe('Type a change, like: raise the shoulder higher')
  })
})

describe('the proposed motion', () => {
  test('each value gets its label, unit and reason', () => {
    expect(valueRows(motion())).toEqual([
      { key: 'shoulder_deg', label: 'Shoulder swing', value: '60°', why: 'The arm goes from the table to head height' },
      { key: 'elbow_deg', label: 'Elbow turn', value: '30°', why: '' },
      { key: 'wrist_deg', label: 'Wrist turn', value: '-30°', why: '' },
      { key: 'every_s', label: 'One lift every', value: '3 s', why: 'Lifts at 1.1, 4.5 and 7.4 s' },
    ])
    const lift = motion({ values: { kind: 'lift', reach_cm: 24, height_cm: 1.6, lift_cm: 10, wrist_deg: 28.649 }, labels: {}, why: {} })
    expect(valueRows(lift).map((row) => `${row.label} ${row.value}`)).toEqual(['Reach 24 cm', 'Grab height 1.6 cm', 'Lift 10 cm', 'Wrist angle 28.6°'])
    expect(valueRows(motion({ values: null }))).toEqual([])
  })

  test('units follow the value name', () => {
    expect(valueText('lift_cm', 10.04)).toBe('10 cm')
    expect(valueText('every_s', 2.97)).toBe('3 s')
    expect(valueText('shoulder_deg', 62.5)).toBe('62.5°')
  })

  test('the working line says what the agent reads', () => {
    expect(thinkingLine(motion({ state: 'thinking', video: { id: 'video-1.mov', name: 'a.mov', duration_s: 13 } }))).toBe('Claude is reading the video')
    expect(thinkingLine(motion({ state: 'thinking', by: '' }))).toBe('Qurie is planning the motion')
  })

  test('measured timing is shown only when the video gave a period', () => {
    expect(measuredLine(motion({ measured: { period_s: 2.97, moves_at: [1.1, 4.5], duration_s: 13 } }))).toBe('Repeats every 3.0 s in the video')
    expect(measuredLine(motion({ measured: { period_s: null, moves_at: [], duration_s: 13 } }))).toBe('')
    expect(measuredLine(motion())).toBe('')
  })

  test('the stage reads as agreeing on the motion', () => {
    expect(taskStatus(snap('motion', { motion: motion({ state: 'thinking' }) }))).toEqual({ text: 'Agreeing on the motion', tone: 'live' })
    expect(taskStatus(snap('motion'))).toEqual({ text: 'Agreeing on the motion', tone: 'idle' })
  })
})

describe('the sim preview', () => {
  test('loops only in the motion stage with a path', () => {
    expect(loopOf(snap('motion'))).toEqual({ joints: PATH.joints, cubes: PATH.cubes, frame_s: 0.065, load: true })
    expect(loopOf(snap('plan'))).toBeNull()
    expect(loopOf(snap('motion', { motion: motion({ path: null }) }))).toBeNull()
    expect(loopChip(snap('motion'))).toBe('Proposed motion · playing')
  })

  test('frames advance with time and wrap around', () => {
    const loop = { joints: PATH.joints, cubes: PATH.cubes, frame_s: 0.5, load: true }
    expect(loopFrame(loop, 0)).toBe(0)
    expect(loopFrame(loop, 600)).toBe(1)
    expect(loopFrame(loop, 1100)).toBe(2)
    expect(loopFrame(loop, 1600)).toBe(0)
    expect(loopFrame({ ...loop, joints: [PATH.joints[0]] }, 5000)).toBe(0)
  })
})
