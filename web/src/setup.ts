import { JOINT_LABELS } from './pose'
import type { SetupLine, Snapshot } from './types'

export const LOW_VOLTS = 10.5

export type ArmCheck = { text: string; ok: boolean; note?: string }

export function armChecks(arm: Snapshot['arm']): ArmCheck[] {
  const all = JOINT_LABELS.length
  const checks: ArmCheck[] = []
  if (arm.motors !== undefined) {
    checks.push({ text: arm.motors === all ? `All ${all} motors answered` : `${arm.motors} of ${all} motors answered`, ok: arm.motors === all })
  }
  if (arm.volts !== undefined) {
    const volts = `${arm.volts.toFixed(1)} V`
    checks.push(arm.volts >= LOW_VOLTS ? { text: `Power is fine, ${volts}`, ok: true } : { text: `Power is low, ${volts}`, ok: false, note: `it stops under ${LOW_VOLTS} V` })
  }
  return checks
}

export const CONNECT_KEYS = ['identify', 'lerobot', 'look']

export const LINE_WORDS: Partial<Record<SetupLine['state'], string>> = { fail: 'Failed', stopped: 'Stopped' }

export function splitLines(lines: SetupLine[]): { connect: SetupLine[]; motion: SetupLine[] } {
  return { connect: lines.filter((line) => CONNECT_KEYS.includes(line.key)), motion: lines.filter((line) => !CONNECT_KEYS.includes(line.key)) }
}
