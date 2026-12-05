export type Stage = 'home' | 'pick' | 'found' | 'pose' | 'mirror' | 'motion' | 'plan' | 'test' | 'tstopped' | 'cert' | 'learn' | 'ready' | 'live' | 'stopped' | 'done'

export type CrewStep = { role: string; name: string; detail: string; state: 'run' | 'ok' | 'fail'; seconds: number }

export type SmallTest = { at: number; held: number; of: number; peak_c: number; lift_rate: number; stopped: number; missed: number }

export type FixLine = { text: string; cites: number[] }

export type ReadyAdvice = {
  state: 'ready'
  by: string
  tests: number
  past: number
  checked: boolean
  labels: string[]
  cause: FixLine[]
  why: FixLine[]
  differences: string[]
}

export type Fold = { state: 'run' | 'done' | 'stuck' | 'stopped' | 'off'; detail: string; done_share: number; left_s: number }

export type SetupLine = { key: string; state: 'ok' | 'run' | 'ask' | 'fail' | 'stopped'; text: string }

export type Candidate = { robot: string; name: string; score: number; why: string }

export type Setup = {
  robot: { status: 'match' | 'ambiguous' | 'unknown'; id: string; confidence: number; description: string; candidates: Candidate[] } | null
  lines: SetupLine[]
  ask: { joint: string; words: string; index: number; question: string; start: number[]; turned: number[] } | null
  moving: boolean
  attached_g: number
  clearance_cm: number | null
  press: 'move' | 'run' | null
}

export type RoundBest = { round: number; cycles_per_hour: number; peak_c: number; passed: boolean }

export type Rounds = {
  round: number
  of: number
  where: 'mac' | 'gpu' | ''
  final: boolean
  status: string
  change: string
  progress: number
  best: RoundBest | null
  history: { round: number; where: string; change: string; cycles_per_hour: number; peak_c: number; gain: number; best: boolean }[]
  done: boolean
  stopped: string
  note: string
}

export type Memory = {
  line: string
  heat: { plan: string; reason: string; saved_at?: string; check_s?: number; agree_c?: number } | null
  check: { agrees: boolean; worst_c: number; joint: string } | null
  prior: { job: string; round: number; day: string } | null
}

export type Cooling = { joint: string; now_c: number; target_c: number; before: string; text: string }

export type Video = { id: string; name: string; duration_s: number | null; bytes: number }

export type Upload = Video

export type SwingValues = { kind: 'swing'; shoulder_deg: number; elbow_deg: number; wrist_deg: number; every_s: number }

export type LiftValues = { kind: 'lift'; reach_cm: number; height_cm: number; lift_cm: number; wrist_deg: number }

export type MotionPath = { joints: number[][]; cubes: number[][]; frame_s: number; seconds: number; start: number[]; end: number[]; lifted: boolean; carry: boolean }

export type MotionChoice = { id: string; label: string; values: SwingValues | LiftValues; summary: string; path: MotionPath | null }

export type MotionQuestion = { text: string; choices: MotionChoice[] }

export type Motion = {
  state: 'ask' | 'thinking' | 'proposed' | 'approved'
  ask: string
  by: string
  model: string
  values: SwingValues | LiftValues | null
  summary: string
  how: string
  why: Record<string, string>
  labels: Record<string, string>
  asked: string
  note: string
  video: { id: string; name: string; duration_s: number | null } | null
  measured: { period_s: number | null; moves_at: number[]; duration_s: number } | null
  path: MotionPath | null
  question?: MotionQuestion | null
  left?: number
}

export type Advice = { state: 'thinking'; by: string } | { state: 'none'; by: string; reason: string } | ReadyAdvice

export type Snapshot = {
  job: string
  stage: Stage
  path: Stage[]
  connected: boolean
  pose_deg: number | null
  arm: { mode: 'sim' | 'real' | 'none'; speed: number; motors?: number; volts?: number; temp_c?: number }
  robot: { id: string; name: string; motor: string; commit: string; license: string } | null
  request: string
  spec: { cube_g: number; lift_cm: number; per_minute: number; minutes: number; stop_at_c: number; cuts_at_c: number } | null
  crew: { steps: CrewStep[]; done: boolean; worked_s: number }
  heat_plan: { cube_g: number; stop_at_c: number; cool_min: number; per_minute: number; keyframes: number[][]; stop_reason?: string; agreed?: boolean } | null
  test: {
    clock_s: number
    phase: 'warm' | 'cool' | 'done'
    hot_joint: string
    hot_c: number
    shoulder_c: number
    temps_c: number[]
    stopped_s: number | null
    series: [number, number][]
    trip: { reason: string; detail: string } | null
  } | null
  cert: {
    passed: boolean
    joint: string
    rth: number
    cth: number
    warm_rmse_c: number
    warm_max_c: number
    cool_rmse_c: number
    cool_max_c: number
    fit_until_s: number
    fit_spans: [number, number][]
    predicted: [number, number][]
    generic?: string[]
  } | null
  learn: {
    progress: number
    iteration: number
    of: number
    tests: SmallTest[]
    paused: string
    finished: boolean
    elapsed_s: number
    per_iteration_s: number
    round_sim_s: number
    where: 'mac' | 'gpu'
    worlds: number
    lift_rate?: number
    sha256?: string
  }
  gate: {
    done: number
    of: number
    share: number
    result: { held: number; of: number; stopped: number; missed: number; peak_c: number; hottest_room_c: number; hottest_peak_c: number; passed: boolean; seconds: number } | null
    prediction: { peak_c: number; band_c: number; room_c: number; series: [number, number][] } | null
    sha256: string
    commit: string
  }
  live: {
    phase: 'start' | 'run' | 'fold' | 'done'
    clock_s: number
    total_s: number
    cycle: number
    of: number
    series: [number, number][]
    shoulder_c: number | null
    predicted_c: number | null
    now_deg: number[]
    worst_deg: number[]
    notes: [number, string][]
    peak_c: number
    trip: { reason: string; detail: string } | null
    folded: boolean
    commit: string
  } | null
  fold: Fold | null
  error: string
  limit: { kind: 'budget' | 'month'; text: string } | null
  check?: { state: 'run' | 'fail' | 'warn'; text: string } | null
  host: 'mac' | 'cloud'
  advice: Advice | null
  rounds?: Rounds
  memory?: Memory | null
  setup?: Setup | null
  cooling?: Cooling | null
  video?: Video | null
  motion?: Motion | null
}

export type ArmFrame = { q: number[]; load: number[] | null; temps: number[] }

export type FieldFrame = {
  at: number
  cycle: number
  stopAt: number
  arms: number
  frames: number
  joints: Float32Array
  cubes: Float32Array
  temps: Float32Array
  alive: Uint8Array
}
