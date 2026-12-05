export const MATCH_POSE = [0, -0.243787, 0.282315, -0.038528, 0, 0.35]
export const JOINT_LABELS = ['Base', 'Shoulder', 'Elbow', 'Wrist', 'Roll', 'Grip']
export const POSE_TOLERANCE_DEG = 3
const NEAR_DEG = 15

const MOVES: ((more: boolean) => string)[] = [
  () => 'Turn the base',
  (more) => (more ? 'Lean the shoulder forward' : 'Lean the shoulder back'),
  (more) => (more ? 'Lower the elbow' : 'Raise the elbow'),
  (more) => (more ? 'Lower the wrist' : 'Raise the wrist'),
  () => 'Twist the wrist',
  (more) => (more ? 'Open the gripper' : 'Close the gripper'),
]

export type PoseGuide = { off: number[]; ok: boolean[]; matched: number; within: number; hint: string }

export function guide(q: number[], target: number[] = MATCH_POSE): PoseGuide {
  const off = target.map((value, index) => ((value - q[index]) * 180) / Math.PI)
  const ok = off.map((degrees) => Math.abs(degrees) <= POSE_TOLERANCE_DEG)
  const matched = ok.filter(Boolean).length
  const worst = off.reduce((best, degrees, index) => (!ok[index] && (best < 0 || Math.abs(degrees) > Math.abs(off[best])) ? index : best), -1)
  const hint = worst < 0 ? `All ${off.length} joints match.` : `${MOVES[worst](off[worst] > 0)}${Math.abs(off[worst]) < NEAR_DEG ? ' a little' : ''}.`
  const within = Math.max(...off.map(Math.abs))
  return { off, ok, matched, within, hint }
}
