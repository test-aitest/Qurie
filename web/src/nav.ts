import { motionStatus } from './motion'
import type { Snapshot } from './types'

export type View = 'home' | 'robots' | 'task'

export type Tone = 'live' | 'ok' | 'idle' | 'warn'

export type Status = { text: string; tone: Tone }

export type PastJob = {
  job: string
  request: string
  cube_g: number | null
  minutes: number | null
  at: number
  heat: boolean | null
  sim: boolean | null
  held?: number | null
  of?: number | null
  run: { arm: string; finished: boolean } | null
}

export function viewOf(hash: string): View {
  const name = hash.replace(/^#/, '')
  return name === 'home' || name === 'robots' ? name : 'task'
}

function lasting(minutes: number): string {
  if (minutes === 60) return 'an hour'
  if (minutes >= 60 && minutes % 60 === 0) return `${minutes / 60} hours`
  return `${minutes} min`
}

export function taskTitle(spec: { cube_g: number | null; minutes: number | null } | null, request: string): string {
  if (!spec || spec.cube_g === null || spec.minutes === null) return request
  return `Lift ${spec.cube_g} g for ${lasting(spec.minutes)}`
}

export function isFolding(s: Snapshot): boolean {
  return s.stage === 'tstopped' && s.fold?.state === 'run'
}

export function isBusy(s: Snapshot): boolean {
  return ((s.stage === 'test' || s.stage === 'learn' || s.stage === 'live') && !s.learn.paused) || isFolding(s)
}

export function taskStatus(s: Snapshot): Status {
  if (s.error) return { text: 'Failed', tone: 'warn' }
  switch (s.stage) {
    case 'motion':
      return motionStatus(s.motion)
    case 'plan':
      return { text: 'Planning', tone: 'live' }
    case 'test':
      return { text: 'Heat calibration', tone: 'live' }
    case 'tstopped':
      return { text: 'Heat calibration stopped', tone: 'idle' }
    case 'cert':
      return s.cert?.passed ? { text: 'Heat calibrated', tone: 'ok' } : { text: 'Heat calibration failed', tone: 'warn' }
    case 'learn': {
      const percent = `${Math.round(s.learn.progress * 100)}%`
      if (s.learn.paused) return { text: `Paused · ${percent}`, tone: 'idle' }
      return s.learn.finished ? { text: 'Trying it in the sim', tone: 'live' } : { text: `Learning · ${percent}`, tone: 'live' }
    }
    case 'ready':
      return { text: 'Ready to run', tone: 'ok' }
    case 'live':
      return { text: 'Running on the arm', tone: 'live' }
    case 'stopped':
      return { text: 'Stopped', tone: 'idle' }
    case 'done':
      return { text: 'Finished', tone: 'ok' }
    default:
      return { text: 'Setting up', tone: 'live' }
  }
}

export function pastStatus(job: PastJob): Status {
  const where = job.run?.arm === 'real' ? 'your arm' : 'the sim arm'
  if (job.run) return job.run.finished ? { text: `Finished on ${where}`, tone: 'ok' } : { text: `Stopped on ${where}`, tone: 'warn' }
  if (job.sim !== null) return job.sim ? { text: 'Passed in the sim', tone: 'ok' } : { text: 'Failed in the sim', tone: 'warn' }
  if (job.heat !== null) return job.heat ? { text: 'Heat calibrated', tone: 'idle' } : { text: 'Heat calibration failed', tone: 'warn' }
  return { text: 'Planned', tone: 'idle' }
}

function dayStart(date: Date): number {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime()
}

export function when(at: number, now: Date = new Date()): string {
  const then = new Date(at * 1000)
  const days = Math.round((dayStart(now) - dayStart(then)) / 86_400_000)
  if (days === 0) return 'today'
  if (days === 1) return 'yesterday'
  const sameYear = then.getFullYear() === now.getFullYear()
  return then.toLocaleDateString('en-US', sameYear ? { month: 'short', day: 'numeric' } : { month: 'short', day: 'numeric', year: 'numeric' })
}
