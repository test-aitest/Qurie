import { minutesLeft, plural } from './format'
import { type PastJob, pastStatus, type Status, taskStatus } from './nav'
import type { Snapshot } from './types'

export type DoctorRow = { name: string; status: string; detail: string }

export type Usage = {
  budget_usd: number
  used_usd: number
  used_s: number
  left_usd: number
  task_usd: number
  task_s: number
  gpu: string
  cpus: number
  learn_cpus: number
  learn_usd_hour: number
  check_usd_hour: number
}

type Host = Snapshot['host']

const SHORT: Record<string, string> = { so101: 'SO-101', go2: 'Go2', g1: 'G1', aloha: 'ALOHA' }

export const ACTIVE_ROBOT = 'robotstudio_so101'

export type Example = { label: string; text: string }

export const EXAMPLES: Example[] = [
  { label: 'Swing to head height', text: 'Swing the 200 g weight up to head height 6 times a minute for an hour.' },
  { label: 'Raise the bag', text: 'Raise the 200 g bag to head height 8 times a minute for an hour.' },
  { label: 'Raise the cup', text: 'Raise the 100 g cup to shoulder height 8 times a minute for 30 minutes.' },
]

export function examplesFor(query: string): Example[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  return EXAMPLES.filter((example) => {
    const said = `${example.label} ${example.text}`.toLowerCase()
    return words.every((word) => said.includes(word))
  })
}

export function robotTile(file: string, name: string, onUsb: boolean): { active: boolean; badge: string; alt: string } {
  const active = file === ACTIVE_ROBOT
  return { active, badge: active ? (onUsb ? 'USB' : 'Sim') : 'Coming soon', alt: active ? `${name} in MuJoCo` : `${name} in MuJoCo, coming soon` }
}

export function armChip(host: Host, robot: boolean, onUsb: boolean): string {
  if (host === 'cloud') return 'SO-101 in the sim'
  return robot ? 'desk-arm · SO-101' : onUsb ? 'SO-101 on USB' : 'Sim arm, no USB arm found'
}

export function robotLine(host: Host, robot: Snapshot['robot'], mode: Snapshot['arm']['mode']): { name: string; arm: string } {
  if (host === 'cloud') return { name: robot ? (SHORT[robot.id] ?? robot.name) : 'No robot yet', arm: 'In the sim' }
  return { name: robot ? 'desk-arm' : 'No robot yet', arm: mode === 'real' ? 'SO-101 on USB' : mode === 'sim' ? 'Sim arm' : 'Not connected' }
}

export function money(value: number): string {
  return `$${value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

export function duration(minutes: number): string {
  const whole = Math.max(0, Math.round(minutes))
  if (whole < 60) return `${whole} min`
  return whole % 60 === 0 ? `${whole / 60} h` : `${Math.floor(whole / 60)} h ${whole % 60} min`
}

export type Budget = { left: string; of: string; used: number; label: string; rows: [string, string][]; note: string }

export function budget(usage: Usage): Budget {
  const left = Math.max(0, usage.left_usd)
  const used = Math.min(usage.budget_usd, usage.used_usd)
  const tasks = Math.floor(left / usage.task_usd + 1e-9)
  const time = duration(((left / usage.task_usd) * usage.task_s) / 60)
  const count = tasks === 0 ? 'under 1 task' : `about ${plural(tasks, 'task', 'tasks')}`
  return {
    left: money(left),
    of: `left of ${money(usage.budget_usd)}`,
    used: usage.budget_usd > 0 ? Math.min(100, (used / usage.budget_usd) * 100) : 100,
    label: `${money(used)} of ${money(usage.budget_usd)} used`,
    rows: [
      ['Used', `${duration(usage.used_s / 60)} · ${money(usage.used_usd)}`],
      ['One task, learn and check', `about ${duration(usage.task_s / 60)} · ${money(usage.task_usd)}`],
      ['Left', left > 0 ? `${count} · ${time}` : 'None'],
    ],
    note: `Billed by the second: ${usage.gpu} GPU with ${usage.learn_cpus} CPUs ${money(usage.learn_usd_hour)} an hour to learn, ${usage.cpus} CPUs ${money(usage.check_usd_hour)} an hour to check. The Qurie server is always on and is not counted here.`,
  }
}

export type Option = { name: string; logo: string | null; soon: boolean }

export type Pick = { label: string; logo: string | null; detail: string; options: Option[] }

const LOGOS: Record<string, string> = {
  MuJoCo: '/mujoco.svg',
  'Isaac Sim': '/logos/nvidia.svg',
  Gemini: '/logos/gemini.svg',
  Claude: '/logos/claude.svg',
  Codex: '/logos/codex.svg',
}

const MODELS = ['Gemini', 'Claude', 'Codex']

function option(name: string, soon: boolean): Option {
  return { name, logo: LOGOS[name] ?? null, soon }
}

export function simulator(row: DoctorRow | undefined): Pick {
  const version = row?.status === 'ok' ? row.detail.match(/^(\d+\.\d+),/)?.[1] : undefined
  return {
    label: 'MuJoCo',
    logo: LOGOS.MuJoCo,
    detail: !row ? 'Checking' : version ? `MuJoCo ${version} · Isaac Sim soon` : row.detail,
    options: [option('MuJoCo', false), option('Isaac Sim', true)],
  }
}

export function aiModel(row: DoctorRow | undefined): Pick {
  const using = row?.status === 'ok' && MODELS.includes(row.detail) ? row.detail : null
  const others = MODELS.filter((name) => name !== using)
  const detail = !row ? 'Checking' : using ? `${others.join(', ')} coming soon` : row.status === 'ok' ? 'Qurie reads set phrases itself' : row.detail
  return {
    label: using ?? 'None',
    logo: using ? LOGOS[using] : null,
    detail,
    options: [option(using ?? 'None', false), ...others.map((name) => option(name, true))],
  }
}

function percent(share: number): string {
  return `${Math.round(share * 100)}%`
}

function checked(result: { passed: boolean; held: number; of: number }): Status {
  const count = `${result.held.toLocaleString('en-US')} of ${result.of.toLocaleString('en-US')}`
  return result.passed ? { text: `Passed · ${count}`, tone: 'ok' } : { text: `Did not pass · ${count}`, tone: 'warn' }
}

export function cloudTaskStatus(s: Snapshot): Status {
  if (s.error) return taskStatus(s)
  const learn = s.learn
  if (s.stage === 'learn' && learn.paused) return { text: `Paused · ${percent(learn.finished ? 1 : learn.progress)}`, tone: 'idle' }
  if (s.stage === 'learn' && !learn.finished) {
    const left = minutesLeft(learn)
    return { text: `Learning now · ${percent(learn.progress)}${left ? ` · ${left} min left` : ''}`, tone: 'live' }
  }
  if (s.stage === 'learn' && s.gate.of) return { text: `Checking in ${s.gate.of.toLocaleString('en-US')} worlds · ${percent(s.gate.share)}`, tone: 'live' }
  if (s.stage === 'ready' && s.gate.result) return checked(s.gate.result)
  return taskStatus(s)
}

export function cloudPastStatus(job: PastJob): Status {
  if (job.sim !== null && typeof job.held === 'number' && typeof job.of === 'number') return checked({ passed: job.sim, held: job.held, of: job.of })
  return pastStatus(job)
}

export function tone(row: DoctorRow | undefined): 'off' | 'good' | 'warn' | 'stop' {
  if (!row || row.status === 'off') return 'off'
  return row.status === 'ok' ? 'good' : row.status === 'warn' ? 'warn' : 'stop'
}
