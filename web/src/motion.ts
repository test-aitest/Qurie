import type { LiftValues, Motion, MotionChoice, MotionQuestion, Snapshot, SwingValues } from './types'

export const VIDEO_ACCEPT = 'video/mp4,video/quicktime,.mov,.mp4,.m4v'
export const MAX_VIDEO_BYTES = 200 * 1024 * 1024
export const VIDEO_TYPE_HINT = 'Pick an MP4 or MOV video'
export const VIDEO_SIZE_HINT = 'Pick a video under 200 MB'
export const NEED_WORDS = 'Say what to do with the video, like: Do a motion like this video with the 200 g weight'

const BY_EXTENSION: Record<string, string> = { mp4: 'video/mp4', m4v: 'video/mp4', mov: 'video/quicktime' }
const LOOSE_TYPES = new Set(['', 'video/x-m4v', 'application/octet-stream'])

const LABELS: Record<string, string> = {
  shoulder_deg: 'Shoulder swing',
  elbow_deg: 'Elbow turn',
  wrist_deg: 'Wrist turn',
  every_s: 'One lift every',
  reach_cm: 'Reach',
  height_cm: 'Grab height',
  lift_cm: 'Lift',
}

const LIFT_LABELS: Record<string, string> = { wrist_deg: 'Wrist angle' }

export type Picked = { file: File; type: string; duration_s: number | null }

export type ValueRow = { key: string; label: string; value: string; why: string }

export type ComposerMode = 'off' | 'wait' | 'motion'

export type Loop = { joints: number[][]; cubes: number[][]; frame_s: number; load: boolean }

export function videoType(file: { name: string; type: string }): string | null {
  if (file.type === 'video/mp4' || file.type === 'video/quicktime') return file.type
  if (!LOOSE_TYPES.has(file.type)) return null
  const extension = file.name.toLowerCase().split('.').pop() ?? ''
  return file.name.includes('.') ? (BY_EXTENSION[extension] ?? null) : null
}

export function videoProblem(file: { name: string; type: string; size: number }): string {
  if (!videoType(file)) return VIDEO_TYPE_HINT
  if (file.size > MAX_VIDEO_BYTES) return VIDEO_SIZE_HINT
  return ''
}

export function videoClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return ''
  const whole = Math.round(seconds)
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

export function chipText(name: string, seconds: number | null | undefined): string {
  const length = videoClock(seconds)
  return length ? `${name} · ${length}` : name
}

function round(value: number): string {
  return String(Math.round(value * 10) / 10)
}

export function valueText(key: string, value: number): string {
  if (key.endsWith('_deg')) return `${round(value)}°`
  if (key.endsWith('_cm')) return `${round(value)} cm`
  if (key.endsWith('_s')) return `${round(value)} s`
  return round(value)
}

export function valueRows(motion: Motion): ValueRow[] {
  const values = motion.values
  if (!values) return []
  return Object.entries(values as SwingValues | LiftValues)
    .filter(([key, value]) => key !== 'kind' && typeof value === 'number')
    .map(([key, value]) => ({
      key,
      label: motion.labels[key] ?? (values.kind === 'lift' ? LIFT_LABELS[key] : undefined) ?? LABELS[key] ?? key,
      value: valueText(key, value as number),
      why: motion.why[key] ?? '',
    }))
}

export function thinkingLine(motion: Motion): string {
  const by = motion.by || 'Qurie'
  return motion.video ? `${by} is reading the video` : `${by} is planning the motion`
}

export function measuredLine(motion: Motion): string {
  const period = motion.measured?.period_s
  if (period === null || period === undefined || !Number.isFinite(period)) return ''
  return `Repeats every ${period.toFixed(1)} s in the video`
}

export function composerMode(s: Snapshot): ComposerMode {
  if (s.stage !== 'motion' || s.error) return 'off'
  const motion = s.motion
  if (!motion || motion.state === 'thinking' || motion.state === 'approved') return 'wait'
  return 'motion'
}

export function composerHint(s: Snapshot): string {
  if (s.motion?.state === 'ask') return 'Add a video, or say the motion in words'
  if (s.motion?.state === 'proposed') return 'Type a change, like: raise the shoulder higher'
  return 'Ask Qurie to change anything'
}

export function motionPayload(text: string, video: string | null): { text?: string; video?: string } | null {
  const words = text.trim()
  if (!words && !video) return null
  return { ...(words ? { text: words } : {}), ...(video ? { video } : {}) }
}

export function sendProblem(text: string, picked: boolean): string {
  if (text.trim()) return ''
  return picked ? NEED_WORDS : 'Type what the robot should do, like the example below'
}

export function loopOf(s: Snapshot): Loop | null {
  const path = s.motion?.path
  if (s.stage !== 'motion' || !path || !path.joints.length) return null
  return { joints: path.joints, cubes: path.cubes, frame_s: path.frame_s, load: true }
}

export function loopChip(s: Snapshot): string {
  if (s.stage !== 'motion') return ''
  if (choiceLoops(s).length >= 2) return `${choiceLoops(s).length === 2 ? 'Two' : 'Three'} candidates · playing`
  if (s.motion?.path && s.motion.state !== 'ask') return 'Proposed motion · playing'
  return 'At rest · waiting for a motion'
}

export function questionIntro(motion: Motion): string {
  return motion.video ? 'I can copy most of your motion. One thing the video doesn’t settle:' : 'One thing your words don’t settle:'
}

export function agreeNote(motion: Motion): string {
  if (motion.values?.kind === 'swing')
    return 'Once you agree, the start and top poses stay the same on every lift. Learning only changes how fast each swing goes and how long it rests.'
  return 'Once you agree, where it grabs and how far it lifts stay the same on every lift. Learning only changes how fast it moves and how long it rests.'
}

export function weightRow(s: Snapshot): ValueRow | null {
  const grams = s.spec?.cube_g
  if (!grams) return null
  return { key: 'weight', label: 'Weight', value: `${grams} g`, why: 'As you asked.' }
}

export function loopFrame(loop: Loop, ms: number): number {
  const frames = loop.joints.length
  if (frames < 2 || loop.frame_s <= 0) return 0
  return Math.floor(ms / 1000 / loop.frame_s) % frames
}

export function motionStatus(motion: Motion | null | undefined): { text: string; tone: 'live' | 'idle' } {
  return { text: 'Agreeing on the motion', tone: motion?.state === 'thinking' || !motion ? 'live' : 'idle' }
}

export type ChoiceLoop = { id: string; chip: string; loop: Loop }

export const MAX_CHOICES = 3

export function openQuestion(motion: Motion | null | undefined): MotionQuestion | null {
  const question = motion?.question
  if (!motion || motion.state !== 'proposed' || !question || question.choices.length < 2) return null
  return { text: question.text, choices: question.choices.slice(0, MAX_CHOICES) }
}

export function canAgree(motion: Motion | null | undefined): boolean {
  return motion?.state === 'proposed' && !openQuestion(motion)
}

export function choiceTitle(choice: Pick<MotionChoice, 'label'>): string {
  const at = choice.label.indexOf(':')
  return (at > 0 ? choice.label.slice(0, at) : choice.label).trim()
}

export function choiceDetail(choice: Pick<MotionChoice, 'label'>): string {
  const at = choice.label.indexOf(':')
  return at > 0 ? choice.label.slice(at + 1).trim() : ''
}

export function choiceChip(choice: Pick<MotionChoice, 'id' | 'label'>): string {
  return `${choice.id} · ${choiceTitle(choice)}`
}

export function useLabel(choice: Pick<MotionChoice, 'id'>): string {
  return `Use ${choice.id}`
}

export function leftLine(motion: Motion | null | undefined): string {
  const left = motion?.left ?? 0
  if (!openQuestion(motion) || left <= 0) return ''
  return left === 1 ? '1 more question after this' : `${left} more questions after this`
}

export function choiceLoops(s: Snapshot): ChoiceLoop[] {
  const question = s.stage === 'motion' ? openQuestion(s.motion) : null
  if (!question) return []
  const loops = question.choices
    .filter((choice) => choice.path && choice.path.joints.length > 0)
    .map((choice) => {
      const path = choice.path as NonNullable<MotionChoice['path']>
      return { id: choice.id, chip: choiceChip(choice), loop: { joints: path.joints, cubes: path.cubes, frame_s: path.frame_s, load: true } }
    })
  return loops.length >= 2 ? loops : []
}
