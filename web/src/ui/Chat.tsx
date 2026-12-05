import { useEffect, useState } from 'react'
import { act } from '../api'
import { clock, joinClasses, learnPlace, minutesLeft, plural, secondsLeft, sentence, span, stretch } from '../format'
import {
  agreeNote,
  choiceDetail,
  choiceTitle,
  composerHint,
  composerMode,
  leftLine,
  measuredLine,
  motionPayload,
  openQuestion,
  questionIntro,
  thinkingLine,
  useLabel,
  valueRows,
  weightRow,
} from '../motion'
import { guide, JOINT_LABELS, type PoseGuide } from '../pose'
import { type ArmCheck, armChecks, LINE_WORDS, splitLines } from '../setup'
import { onArm } from '../store'
import { ArmCanvas } from '../three/ArmCanvas'
import { ARM_JOINTS } from '../three/model'
import type { Advice, Cooling, CrewStep, FixLine, ReadyAdvice, Setup, SetupLine, SmallTest, Snapshot } from '../types'
import { coolShare, stopNote } from '../heat'
import { learnShare, roundsOn } from '../rounds'
import { useVideoPick, type VideoPick } from '../video'
import { AttachButton, AttachInput, VideoChip } from './Attach'
import * as I from './icons'

const FACES: Record<string, () => React.JSX.Element> = {
  Setup: I.FaceSetup,
  Robot: I.FaceRobot,
  Scene: I.FaceScene,
  Gate: I.FaceGate,
  Coach: I.FaceCoach,
}

function minutes(seconds: number): string {
  const value = Math.max(1, Math.round(seconds / 60))
  return `${value} min`
}

function spanWords(spans: [number, number][]): string {
  if (spans.length < 2) return 'the first part'
  return `the first ${minutes(spans[0][1] - spans[0][0])} of warming and ${minutes(spans[1][1] - spans[1][0])} of cooling`
}

function run(action: string, payload: object = {}) {
  return () => {
    act(action, payload).catch((error: Error) => window.dispatchEvent(new CustomEvent('qurie:error', { detail: error.message })))
  }
}

const HOLD_MS = 1000

function PoseHint({ real }: { real: boolean }) {
  const [pose, setPose] = useState<PoseGuide | null>(null)
  useEffect(() => {
    let latest: number[] | null = null
    let since = 0
    let sent = false
    const stop = onArm((frame) => {
      latest = frame.q
    })
    const timer = window.setInterval(() => {
      if (!latest) return
      const next = guide(latest)
      setPose(next)
      if (next.matched < next.ok.length) {
        since = 0
        return
      }
      since ||= performance.now()
      if (!sent && performance.now() - since >= HOLD_MS) {
        sent = true
        run('use_arm', { within_deg: next.within })()
      }
    }, 200)
    return () => {
      stop()
      window.clearInterval(timer)
    }
  }, [])
  const all = pose !== null && pose.matched === pose.ok.length
  return (
    <div className="hint">
      {pose && (
        <>
          <p>
            <b>{all || real ? pose.hint : 'The sim arm is moving into the picture.'}</b>
            {!all && ` ${pose.matched} of ${pose.ok.length} joints match.`}
          </p>
          <div className="jchips">
            {JOINT_LABELS.map((name, index) => (
              <span className={joinClasses('jc', pose.ok[index] ? 'ok' : 'wait')} key={name}>
                <i className="dot" />
                {pose.ok[index] ? name : `${name} ${Math.round(Math.abs(pose.off[index]))}°`}
              </span>
            ))}
          </div>
        </>
      )}
      <button className="quiet" type="button" onClick={run('use_arm', all ? { within_deg: pose.within } : {})} style={{ alignSelf: 'flex-start' }}>
        {all ? 'Continue' : 'Skip ahead'}
      </button>
    </div>
  )
}

function Steps({ steps }: { steps: CrewStep[] }) {
  return (
    <ul className="steps">
      {steps.map((step) => {
        const Face = FACES[step.role] ?? I.FaceSetup
        return (
          <li className={joinClasses('step', step.state === 'ok' && 'is-ok', step.state === 'fail' && 'is-fail')} key={step.role + step.name}>
            <span className="fc lk" title={step.role}>
              <Face />
            </span>
            <span className="n">{step.name}</span>
            <span className="d">{step.state === 'ok' ? step.detail : step.state === 'fail' ? 'Failed' : ''}</span>
            <span className="st">
              {step.state === 'run' && <span className="spn" style={{ animation: 'spin .8s linear infinite' }} />}
              {step.state === 'ok' && (
                <span className="ok" style={{ animationDelay: '0s' }}>
                  <I.StepOk />
                </span>
              )}
              {step.state === 'fail' && (
                <span className="bad" role="img" aria-label="Failed">
                  <I.StepFail />
                </span>
              )}
            </span>
          </li>
        )
      })}
    </ul>
  )
}

function Check({ children, note, why }: { children: React.ReactNode; note?: string; why?: string }) {
  return (
    <li>
      <span className="y">
        <I.Check />
      </span>
      <span>
        {children}
        {note && <span className="m"> {note}</span>}
        {why && <span className="why">{why}</span>}
      </span>
    </li>
  )
}

function HeatBar({ share, cooling }: { share: number; cooling: Cooling | null }) {
  const key = cooling ? `${cooling.joint} ${cooling.target_c} ${cooling.before}` : ''
  const [first, setFirst] = useState({ key: '', c: 0 })
  if (cooling && first.key !== key) setFirst({ key, c: cooling.now_c })
  const start = cooling && first.key === key ? first.c : (cooling?.now_c ?? 0)
  const width = cooling ? coolShare(start, cooling.now_c, cooling.target_c) : share
  return (
    <>
      <div className="bar">
        <i style={{ width: `${(Math.min(1, width) * 100).toFixed(1)}%` }} />
      </div>
      {cooling && (
        <p className="cool" role="status">
          <span className="sline-spn" />
          <span>
            {cooling.text}
            <span className="m"> · now {Math.round(cooling.now_c)} °C</span>
          </span>
        </p>
      )}
    </>
  )
}

function ArmCheckRow({ check }: { check: ArmCheck }) {
  if (check.ok) return <Check note={check.note}>{check.text}</Check>
  return (
    <li>
      <span className="x">
        <I.StepFail />
      </span>
      <span>
        {check.text}
        {check.note && <span className="m"> {check.note}</span>}
      </span>
    </li>
  )
}

function LineIcon({ state }: { state: SetupLine['state'] }) {
  if (state === 'run') return <span className="spn sline-spn" />
  if (state === 'ok')
    return (
      <span className="si good">
        <I.Check />
      </span>
    )
  if (state === 'ask')
    return (
      <span className="si ask">
        <I.Ask />
      </span>
    )
  return (
    <span className="si stop">
      <I.Halt />
    </span>
  )
}

function SetupLines({ lines }: { lines: SetupLine[] }) {
  if (!lines.length) return null
  return (
    <ul className="slines">
      {lines.map((line) => (
        <li className={`sline is-${line.state}`} key={line.key}>
          <LineIcon state={line.state} />
          <span>
            {LINE_WORDS[line.state] && <b>{LINE_WORDS[line.state]}. </b>}
            {sentence(line.text)}
          </span>
        </li>
      ))}
    </ul>
  )
}

const ASK_FRAMING = { scale: 1.05, x: 0.5, y: 0.5 }

function AskCard({ ask }: { ask: NonNullable<Setup['ask']> }) {
  return (
    <div className="card askc">
      <h3>Does the arm turn like this?</h3>
      <p className="m">I couldn't tell which way the {ask.words} turns. The picture turns it a little from where it is now.</p>
      <div className="askpic">
        <ArmCanvas
          label={`The ${ask.words} turning a little in the sim, from where the arm is now`}
          swing={{ from: ask.start, to: ask.turned }}
          target={ask.start}
          framing={ASK_FRAMING}
        />
      </div>
      <div className="btns">
        <button className="go" type="button" onClick={run('answer', { joint: ask.joint, same: true })}>
          Yes
        </button>
        <button className="quiet" type="button" onClick={run('answer', { joint: ask.joint, same: false })}>
          No
        </button>
      </div>
    </div>
  )
}

function Weight({ setup, grams, now }: { setup: Setup; grams: number; now: boolean }) {
  if (setup.attached_g > 0) {
    return (
      <div className="wrow">
        <span className="si good">
          <I.Check />
        </span>
        <span>
          The {setup.attached_g} g weight is on the gripper
          {setup.clearance_cm !== null && <span className="m"> {setup.clearance_cm} cm clear of the desk</span>}
        </span>
        {now && (
          <button className="quiet sm" type="button" onClick={run('unload')}>
            Take it off
          </button>
        )}
      </div>
    )
  }
  return (
    <div className="wrow">
      <span className="si ask">
        <I.Ask />
      </span>
      <span>Fix the {grams} g weight to the gripper</span>
      {now && (
        <button className="quiet sm" type="button" onClick={run('attach', { grams })}>
          It is on
        </button>
      )}
    </div>
  )
}

function Assistant({ group, children }: { group: string; children: React.ReactNode }) {
  return (
    <div className={`msg ${group}`}>
      <div className="ab">
        <span className="who">
          <I.Who />
        </span>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0, flex: 1 }}>{children}</div>
      </div>
    </div>
  )
}

function MotionBlock({ s, pick }: { s: Snapshot; pick: VideoPick }) {
  const [problem, setProblem] = useState('')
  const motion = s.motion
  if (!motion) return null
  const here = s.stage === 'motion'
  const fromChange = motion.video && motion.video.id !== s.video?.id ? motion.video : null
  const rows = valueRows(motion)
  const weight = weightRow(s)
  const measured = measuredLine(motion)
  const question = openQuestion(motion)
  const more = leftLine(motion)
  const agree = () => {
    setProblem('')
    act('motion_ok').catch((error: Error) => setProblem(error.message))
  }
  const choose = (choice: string) => () => {
    setProblem('')
    act('motion_choose', { choice }).catch((error: Error) => setProblem(error.message))
  }
  return (
    <>
      {(motion.asked || fromChange) && motion.state !== 'approved' && (
        <div className="ub said">
          {motion.asked}
          {fromChange && <VideoChip name={fromChange.name} seconds={fromChange.duration_s} />}
        </div>
      )}
      {motion.state === 'ask' && (
        <>
          <p>{motion.ask}</p>
          {here && (
            <div className="btns">
              <button className="quiet addv" type="button" onClick={pick.open}>
                <I.Plus />
                Add a video
              </button>
            </div>
          )}
          <p className="m">I’ll show how your arm would do it before anything moves.</p>
        </>
      )}
      {motion.state === 'thinking' && (
        <p className="cool" role="status">
          <span className="sline-spn" />
          <span>{thinkingLine(motion)}</span>
        </p>
      )}
      {motion.state === 'proposed' && question && (
        <div className="card motcard">
          <p>{questionIntro(motion)}</p>
          <h3>{sentence(question.text)}</h3>
          <ul className="cands">
            {question.choices.map((choice) => (
              <li key={choice.id}>
                <span className="ct">{choice.id}</span>
                <span className="cn">
                  <b>{choiceTitle(choice)}</b>
                  {choiceDetail(choice) && <span>{sentence(choiceDetail(choice))}</span>}
                </span>
                {here && (
                  <button className="quiet" type="button" onClick={choose(choice.id)}>
                    {useLabel(choice)}
                  </button>
                )}
              </li>
            ))}
          </ul>
          {more && <p className="m">{more}</p>}
          {here && <CardAsk placeholder="Describe it in your own words" setProblem={setProblem} />}
          {problem && (
            <p className="m" role="alert">
              {problem}
            </p>
          )}
        </div>
      )}
      {motion.state === 'proposed' && !question && (
        <>
          {motion.how && <p>{sentence(motion.how)}</p>}
          <div className="card motcard">
            <h3>Proposed motion on your arm</h3>
            <ul className="checks">
              {[...rows, ...(weight ? [weight] : [])].map((row) => (
                <Check key={row.key} why={row.why ? sentence(row.why) : undefined}>
                  {row.label} <b>{row.value}</b>
                </Check>
              ))}
            </ul>
            {measured && <p className="m">{measured}</p>}
            {motion.path && !motion.path.lifted && <p className="m">In the sim this motion does not finish the lift yet.</p>}
            {motion.note && <p className="m">{sentence(motion.note)}</p>}
            <p className="m">{agreeNote(motion)}</p>
            {here && (
              <>
                <div className="btns">
                  <button className="go" type="button" onClick={agree}>
                    Yes, use this motion
                  </button>
                </div>
                <CardAsk placeholder="Tell Qurie what to change" setProblem={setProblem} />
              </>
            )}
            {problem && (
              <p className="m" role="alert">
                {problem}
              </p>
            )}
          </div>
        </>
      )}
      {motion.state === 'approved' && (
        <p>
          <b>Motion fixed.</b> {sentence(motion.summary)}
        </p>
      )}
    </>
  )
}

function CardAsk({ placeholder, setProblem }: { placeholder: string; setProblem: (text: string) => void }) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = () => {
    const words = text.trim()
    if (!words || busy) return
    setBusy(true)
    act('motion_change', { text: words })
      .then(() => setText(''))
      .catch((error: Error) => setProblem(error.message))
      .finally(() => setBusy(false))
  }
  return (
    <div className="cask">
      <input
        className="txt"
        type="text"
        aria-label={placeholder}
        placeholder={placeholder}
        value={text}
        onChange={(event) => {
          setText(event.target.value)
          setProblem('')
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.nativeEvent.isComposing) {
            event.preventDefault()
            submit()
          }
        }}
      />
      <button className="send" type="button" aria-label="Send the change" disabled={busy || !text.trim()} onClick={submit}>
        <I.Send />
      </button>
    </div>
  )
}

function Composer({ s, pick, problem, setProblem }: { s: Snapshot; pick: VideoPick; problem: string; setProblem: (text: string) => void }) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const mode = composerMode(s)
  if (mode === 'off') {
    return (
      <div className="composer is-off" aria-disabled="true">
        <span className="ph">Ask Qurie to change anything</span>
        <div className="tools">
          <span className="robot">
            <i className={s.arm.mode === 'none' ? 'dot off' : 'dot good'} />
            {s.robot ? 'desk-arm' : 'No robot yet'}
          </span>
          <span className="sp" />
          <button className="send" type="button" aria-label="Send" disabled>
            <I.Send />
          </button>
        </div>
      </div>
    )
  }
  const ready = mode === 'motion' && !busy
  const submit = () => {
    if (!ready) return
    if (!motionPayload(text, pick.picked ? 'video' : null)) {
      setProblem('Type a change or add a video')
      return
    }
    setBusy(true)
    const send = async () => {
      if (pick.picked) setProblem('Sending the video')
      const video = await pick.send()
      await act('motion_change', motionPayload(text, video) ?? {})
      setText('')
      setProblem('')
      pick.clear()
    }
    send()
      .catch((error: Error) => setProblem(error.message))
      .finally(() => setBusy(false))
  }
  return (
    <div className="composer is-on">
      {pick.picked && <VideoChip name={pick.picked.file.name} seconds={pick.picked.duration_s} onRemove={pick.clear} />}
      <textarea
        className="txt"
        aria-label="Message Qurie"
        placeholder={composerHint(s)}
        value={text}
        rows={1}
        onChange={(event) => {
          setText(event.target.value)
          setProblem('')
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault()
            submit()
          }
        }}
      />
      <div className="tools">
        <AttachInput pick={pick} />
        <AttachButton pick={pick} />
        <span className="robot">
          <i className={s.arm.mode === 'none' ? 'dot off' : 'dot good'} />
          {s.robot ? 'desk-arm' : 'No robot yet'}
        </span>
        <span className="sp" />
        <button className="send" type="button" aria-label="Send" disabled={!ready} onClick={submit}>
          <I.Send />
        </button>
      </div>
      {problem && (
        <div className="hx-hint" role="status">
          {problem}
        </div>
      )}
    </div>
  )
}

function failures(test: SmallTest): string {
  const failed = test.of - test.held
  if (failed === 0) return ''
  const parts = [test.stopped ? `${test.stopped} hit ${'the stop temperature'}` : '', test.missed ? `${test.missed} missed lifts` : ''].filter(Boolean)
  return ` Of the ${failed} that failed, ${parts.join(' and ')}.`
}

function testNote(test: SmallTest, index: number, tests: SmallTest[], last: boolean, minutes: number) {
  const count = `${test.held} of ${test.of}`
  if (index === 0) return `${count}. Expected before it learns.`
  const before = tests[index - 1]
  if (last) {
    return (
      <>
        <b>
          {count} held {span(minutes, true)}.
        </b>
        {failures(test)}
      </>
    )
  }
  if (test.held > before.held && before.held === 0) return `${count}. It is learning.`
  return `${count}.`
}

function gateFailures(result: NonNullable<Snapshot['gate']['result']>): string {
  const parts = []
  if (result.stopped) parts.push(`${plural(result.stopped, 'stopped', 'stopped')} at the heat limit`)
  if (result.missed) parts.push(`${plural(result.missed, 'missed', 'missed')} lifts`)
  return parts.length ? ` ${parts.join(', ')}.` : ''
}

function gateMisses(result: NonNullable<Snapshot['gate']['result']>, stopAt: number): string[] {
  const parts = []
  if (result.stopped) parts.push(`${result.stopped.toLocaleString('en-US')} stopped at ${stopAt} °C`)
  if (result.missed) parts.push(`${result.missed.toLocaleString('en-US')} missed lifts`)
  return parts
}

function listed(parts: string[]): string {
  return parts.length < 2 ? (parts[0] ?? '') : `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}`
}

function fromWhat(advice: ReadyAdvice, worlds: number): string {
  return listed(
    [
      advice.tests ? plural(advice.tests, 'small test', 'small tests') : '',
      advice.past ? `${plural(advice.past, 'past fix', 'past fixes')} on this arm` : '',
      advice.checked ? `the ${worlds.toLocaleString('en-US')}-world check` : '',
    ].filter(Boolean),
  )
}

function Cited({ line }: { line: FixLine }) {
  return (
    <p>
      {line.text}
      <sup>{line.cites.join(' ')}</sup>
    </p>
  )
}

function FixCard({ advice, worlds, other, onOther, note }: { advice: Advice | null; worlds: number; other: string; onOther: () => void; note: string }) {
  if (!advice) return null
  if (advice.state === 'thinking') {
    return (
      <p className="auto fxwait">
        <span className="spn" style={{ position: 'relative', display: 'block', width: 14, height: 14 }} />
        <span>{advice.by} is looking for why, from the tests so far</span>
      </p>
    )
  }
  if (advice.state === 'none') {
    return (
      <p className="m">
        No fix from {advice.by}. {advice.reason}.
      </p>
    )
  }
  return (
    <>
      <div className="fx">
        <p className="fxby">
          Suggested by {advice.by}, from {fromWhat(advice, worlds)}
        </p>
        {[...advice.cause, ...advice.why].map((line) => (
          <Cited line={line} key={line.text} />
        ))}
        <div className="fxch">
          <b>Try instead</b>
          {advice.differences.map((line) => (
            <span key={line}>{line}</span>
          ))}
        </div>
        <ol className="fxsrc" aria-label="Sources">
          {advice.labels.map((label, index) => (
            <li key={label}>
              <i>{index + 1}</i>
              {label}
            </li>
          ))}
        </ol>
      </div>
      <div className="btns">
        <button className="go" type="button" onClick={run('try_fix')}>
          Try that
        </button>
        <button className="quiet" type="button" onClick={onOther}>
          {other}
        </button>
      </div>
      <p className="m">{note}</p>
    </>
  )
}

function LearnCard({ s }: { s: Snapshot }) {
  const learn = s.learn
  const rounds = roundsOn(s) ? s.rounds : undefined
  const progress = learnShare(s)
  const done = learn.tests.length
  const of = learn.tests[0]?.of ?? 64
  const pct = Math.round(progress * 100)
  const left = minutesLeft(learn)
  const nextTest = Math.min(100, done * 10)
  const minutes = s.spec?.minutes ?? 60
  const label = learn.finished ? 'Learned, and tried in the test worlds' : learn.paused ? 'Paused, waiting for you' : `Learning to lift for ${stretch(minutes)}`
  const leftText = learn.finished
    ? `Learned in ${Math.round(learn.elapsed_s / 60)} min on ${learnPlace(s.host, learn.where)}`
    : learn.paused
      ? learn.paused
      : rounds && done
        ? `Next small test at ${nextTest}% of this round`
        : left
          ? `About ${left} min left · next test at ${nextTest}%`
          : 'Building the practice worlds'
  const ticks = rounds && rounds.of > 1 ? Array.from({ length: rounds.of - 1 }, (_, k) => ((k + 1) / rounds.of) * 100) : [10, 20, 30, 40, 50, 60, 70, 80, 90]
  return (
    <div className="card lcard2 lq-card">
      <div className="lq-h">
        <span className="fc lk fl" title="Coach">
          <span className="fw">
            <I.CoachWorking />
          </span>
          <span className="fd">
            <I.CoachDone />
          </span>
        </span>
        <b className="ll">{label}</b>
        <span className="lq-pc mono">{pct}%</span>
      </div>
      {rounds?.status && <p className="lq-st">{rounds.status}</p>}
      {rounds?.change && !learn.finished && <p className="m lq-ch">{sentence(rounds.change)}</p>}
      <div className="lq-bar" role="progressbar" aria-label="Learning" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
        <span className="lq-fill" style={{ width: `${(progress * 100).toFixed(1)}%` }} />
        {ticks.map((at) => (
          <i className={joinClasses('lq-tk', progress * 100 >= at - 1e-6 && 'past')} style={{ left: `${at}%` }} key={at} />
        ))}
      </div>
      <p className="m lq-left">{leftText}</p>
      <ul className="lq-lv">
        {learn.tests.map((test, index) => (
          <li className={index === done - 1 ? 'last' : index < done - 4 ? 'off' : ''} key={test.at}>
            <time>{Math.round(test.at * 100)}%</time>
            <span>{testNote(test, index, learn.tests, index === done - 1, minutes)}</span>
          </li>
        ))}
      </ul>
      {rounds?.note && <p className="m lq-note">{rounds.note}</p>}
      <p className="m lq-rule">
        A test at every 10%, {of} tries each. If 3 tests in a row don't get better, I pause and ask you.
        {rounds ? ' Each round starts from the best so far, and I stop after 3 rounds that gain under 2%.' : ''}
      </p>
      {!learn.finished && !(learn.paused && s.advice?.state === 'ready') && (
        <div className="btns">
          {learn.paused ? (
            <button className="go" type="button" onClick={run('resume')}>
              Resume learning
            </button>
          ) : (
            <button className="quiet" type="button" onClick={run('stop')}>
              Stop learning
            </button>
          )}
        </div>
      )}
    </div>
  )
}

function FoldBack({ s }: { s: Snapshot }) {
  const fold = s.fold
  if (fold?.state === 'run') {
    return (
      <>
        <div className="bar">
          <i style={{ width: `${(fold.done_share * 100).toFixed(1)}%` }} />
        </div>
        <p>Folding back the way it came, slowly. About {secondsLeft(fold.left_s, s.arm.speed)} s left.</p>
      </>
    )
  }
  if (fold?.state === 'done') return <p>Folded where it rested. The motors are off.</p>
  if (fold?.state === 'off') return <p>The motors are off. Set the arm down where it rests.</p>
  if (fold?.state === 'stuck') {
    return (
      <>
        <p>{fold.detail}. Hold the arm with one hand, then turn the motors off.</p>
        <div className="btns">
          <button className="go" type="button" onClick={run('release_arm')}>
            Turn the motors off
          </button>
        </div>
      </>
    )
  }
  return (
    <>
      <p>
        {fold?.state === 'stopped'
          ? 'Stopped on the way back. The arm is holding still where it was.'
          : (s.test?.trip?.detail ?? 'The arm is holding still where it was. Nothing moves until you say so.')}
      </p>
      <div className="btns">
        <button className="go" type="button" onClick={run('fold_back')}>
          Fold it back
        </button>
        {!fold && (
          <button className="quiet" type="button" onClick={run('resume')}>
            Resume
          </button>
        )}
      </div>
    </>
  )
}

export function Chat({ s, onResize }: { s: Snapshot; onResize: React.PointerEventHandler<HTMLDivElement> }) {
  const spec = s.spec
  const plan = s.heat_plan
  const test = s.test
  const cert = s.cert
  const crewDone = s.crew.done
  const crewFailed = s.crew.steps.some((step) => step.state === 'fail')
  const final = s.learn.tests[s.learn.tests.length - 1]
  const armWord = s.arm.mode === 'sim' ? 'the sim arm' : 'your arm'
  const minutes = spec?.minutes ?? 60
  const gate = s.gate
  const lv = s.live
  const liveInBand = !lv || lv.shoulder_c === null || lv.predicted_c === null || Math.abs(lv.shoulder_c - lv.predicted_c) <= (gate.prediction?.band_c ?? 2) + 0.5
  const stopAt = spec?.stop_at_c ?? 60
  const [later, setLater] = useState('')
  const failed = gate.result && !gate.result.passed ? gate.result : null
  const real = s.arm.mode === 'real'
  const setup = s.setup ?? null
  const lines = splitLines(setup?.lines ?? [])
  const onSetupPath = s.path.includes('found')
  const pickFrom = setup?.robot && setup.robot.status !== 'match' ? setup.robot.candidates : null
  const pressMove = setup ? setup.press === 'move' : crewDone && Boolean(plan && spec)
  const pressRun = setup ? setup.press === 'run' : Boolean(gate.result?.passed)
  const [problem, setProblem] = useState('')
  const pick = useVideoPick(setProblem)
  const crewIdle = crewDone || crewFailed || (s.stage === 'motion' && Boolean(s.motion) && s.motion?.state !== 'thinking')
  return (
    <section className="chat" aria-label="Conversation">
      <div className="thread">
        <div className="inner">
          <div className="msg g-plan nc">
            <div className="ub">
              {s.request}
              {s.video && <VideoChip name={s.video.name} seconds={s.video.duration_s} />}
            </div>
          </div>
          <div className="msg g-pick">
            <div className="ub ubp">
              {s.request}
              {s.video && <VideoChip name={s.video.name} seconds={s.video.duration_s} />}
            </div>
          </div>
          <section className="msg g-setup" aria-labelledby="setup-title">
            <h2 className="suh" id="setup-title">
              <I.Robot />
              <span>
                Set up your arm. <span className="m">Only the first time.</span>
              </span>
            </h2>
            <Assistant group="g-pick">
              {pickFrom?.length ? (
                <>
                  <p>{setup?.robot?.description ? sentence(setup.robot.description) : `This looks like an ${pickFrom[0].name}. Is it this one?`}</p>
                  <ul className="cands">
                    {pickFrom.map((candidate, index) => (
                      <li className={index === 0 ? 'best' : undefined} key={candidate.robot}>
                        <span className="ct ci">
                          <I.Robot />
                        </span>
                        <span className="cn">
                          <b>{candidate.name}</b>
                          <span>{candidate.why}</span>
                        </span>
                        {index === 0 && <span className="bm">Best match</span>}
                      </li>
                    ))}
                  </ul>
                  {s.stage === 'pick' && (
                    <div className="btns">
                      {pickFrom.map((candidate, index) => (
                        <button className={index === 0 ? 'go' : 'quiet'} type="button" onClick={run('pick', { robot: candidate.robot })} key={candidate.robot}>
                          Use {candidate.name}
                        </button>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <>
                  <p>Which arm is this? I can connect the SO-101 follower today.</p>
                  <ul className="cands">
                    <li className="best">
                      <span className="ct ci">
                        <I.Robot />
                      </span>
                      <span className="cn">
                        <b>SO-101 follower</b>
                        <span>LeRobot · 6 STS3215 motors</span>
                      </span>
                      <span className="bm">Supported</span>
                    </li>
                  </ul>
                  {s.stage === 'pick' && (
                    <div className="btns">
                      <button className="go" type="button" onClick={run('pick', { robot: 'so101' })}>
                        Use SO-101
                      </button>
                    </div>
                  )}
                </>
              )}
              <p className="m">The model comes from MuJoCo Menagerie and is pinned to one version.</p>
            </Assistant>
            <Assistant group="g-found">
              <p>{s.arm.mode === 'real' ? 'I found an SO-101 on USB.' : 'No arm on USB, so I connected the sim arm. It answers like 6 STS3215 motors.'}</p>
              <div className="card">
                <ul className="checks">
                  {armChecks(s.arm).map((check) => (
                    <ArmCheckRow check={check} key={check.text} />
                  ))}
                </ul>
                {real && <SetupLines lines={lines.connect} />}
                {real ? (
                  <>
                    <h3>Plan the task next</h3>
                    <p>The arm stays still for now. It moves itself to its start pose only after you say it may move.</p>
                    {s.stage === 'found' && (
                      <div className="btns">
                        <button className="go" type="button" onClick={run('not_now')}>
                          Continue
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <h3>Bring this arm into the sim?</h3>
                    <p>Takes a moment. Nothing on your desk moves.</p>
                  </>
                )}
                {s.stage === 'found' && !real && (
                  <div className="btns">
                    <button className="go" type="button" onClick={run('bring_in')}>
                      Bring it in
                    </button>
                    <button className="quiet" type="button" onClick={run('not_now')}>
                      Not now
                    </button>
                  </div>
                )}
                {s.stage !== 'found' && !s.path.includes('pose') && (
                  <p className="m">{real ? 'Saved as desk-arm, so the next task skips this setup.' : 'Not now. Saved as desk-arm, so the next task skips this setup.'}</p>
                )}
              </div>
            </Assistant>
            <Assistant group="g-pose">
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <h3>Bring in desk-arm</h3>
                  <span className="pc">Step {s.stage === 'pose' ? 2 : 3} of 3</span>
                </div>
                <div className="bar">
                  <i style={{ width: s.stage === 'pose' ? '33%' : '100%', transition: 'width .6s var(--ease)' }} />
                </div>
                <ul className="pstep">
                  <li className="ps ps1">
                    <span className="b">1</span>
                    <span>Clamp the base to the desk</span>
                    <span className="r">Done</span>
                  </li>
                  <li className={joinClasses('ps ps2', s.stage !== 'pose' && s.pose_deg === null && 'skipped')}>
                    <span className="b">2</span>
                    <span>Hold the arm like the picture</span>
                    <span className="r">{s.stage !== 'pose' && s.pose_deg === null ? 'Skipped' : `${JOINT_LABELS.length} joints`}</span>
                  </li>
                  <li className="ps ps3">
                    <span className="b">3</span>
                    <span>Move it by hand</span>
                    <span className="r">The sim follows</span>
                  </li>
                </ul>
              </div>
              <span className="g-pose-only">{s.stage === 'pose' && <PoseHint real={s.arm.mode === 'real'} />}</span>
            </Assistant>
            <Assistant group="g-mirror">
              <div className="card">
                <h3>desk-arm is ready</h3>
                <ul className="checks">
                  {s.pose_deg === null ? (
                    <li>
                      <span className="na">
                        <I.NotTried />
                      </span>
                      <span className="m">Not checked: the picture pose, you skipped it</span>
                    </li>
                  ) : (
                    <Check note={`on all ${JOINT_LABELS.length} joints`}>Matched the picture within {s.pose_deg.toFixed(1)}°</Check>
                  )}
                  <Check note="the next task skips this setup">Saved as desk-arm</Check>
                </ul>
                {s.stage === 'mirror' && (
                  <button className="go wide" type="button" onClick={run('plan')}>
                    Use desk-arm
                    <I.Arrow />
                  </button>
                )}
              </div>
            </Assistant>
          </section>
          <Assistant group="g-plan">
            {s.memory?.line && <p className="mem">{s.memory.line}</p>}
            {!onSetupPath && <SetupLines lines={lines.connect} />}
            {s.crew.steps.length > 0 && (
              <span className="think">
                <I.Think />
                {crewIdle ? `Worked for ${s.crew.worked_s} s` : 'Working'}
              </span>
            )}
            <Steps steps={s.crew.steps} />
            <MotionBlock s={s} pick={pick} />
            {crewDone && plan && spec && (
              <div className="card plancard">
                <h3>First, heat calibration on {armWord}</h3>
                <p>
                  The sim doesn't know yet how fast {s.arm.mode === 'real' ? 'your motors heat' : 'these motors heat'} up. I measure it on {armWord} before I trust the sim.
                </p>
                <ul className="checks">
                  <Check note={`${plan.per_minute} a minute, all ${JOINT_LABELS.length} motors measured`}>
                    {plan.cube_g ? `Repeat the ${plan.agreed ? 'agreed' : 'task'} motion with the ${plan.cube_g} g weight` : `Repeat the ${plan.agreed ? 'agreed' : 'task'} motion`}
                  </Check>
                  <Check note={`your motors cut power at ${spec.cuts_at_c} °C`} why={stopNote(plan.stop_reason)}>
                    Stop at {plan.stop_at_c} °C
                  </Check>
                  <Check>Fold and cool for {plan.cool_min} min</Check>
                </ul>
                {real && setup && plan.cube_g > 0 && <Weight setup={setup} grams={plan.cube_g} now={s.stage === 'plan'} />}
                <p className="m">
                  {real
                    ? `Clear the desk around the arm. It moves itself to its start pose, then repeats ${plan.agreed ? 'the motion you agreed' : 'the task motion'}. Stop or Esc stops it any time.`
                    : s.arm.speed > 1
                      ? `The sim arm runs ${s.arm.speed}× faster than real time.`
                      : 'The sim arm runs in real time, at the agreed pace.'}
                </p>
                {pressMove && (
                  <div className="btns">
                    <button className="go" type="button" onClick={run('start_test')}>
                      <I.Play />
                      {real ? 'The arm will move from here' : 'Start heat calibration'}
                    </button>
                  </div>
                )}
              </div>
            )}
            <SetupLines lines={lines.motion} />
            {setup?.ask && <AskCard ask={setup.ask} />}
          </Assistant>
          <Assistant group="g-test">
            <div className="card">
              <div className="hd">
                <span className="fc lk fl" title="Robot">
                  <span className="fw">
                    <I.RobotWorking />
                  </span>
                  <span className="fd">
                    <I.RobotDone />
                  </span>
                </span>
                <h3 style={{ flex: 1 }}>Heat calibration on {armWord}</h3>
                <span className="pc mono">{clock(test?.clock_s ?? 0)}</span>
              </div>
              <HeatBar
                share={test ? test.clock_s / Math.max(1, (test.stopped_s ?? test.clock_s + 600) + (plan?.cool_min ?? 20) * 60) : 0}
                cooling={s.stage === 'test' ? (s.cooling ?? null) : null}
              />
              <ul className="pstep">
                <li className="ps tps tps1">
                  <span className="b">1</span>
                  <span>Warm up to {plan?.stop_at_c ?? 60} °C</span>
                  <span className="r">
                    <span className="now1">{test ? `${JOINT_LABELS[Math.max(0, ARM_JOINTS.indexOf(test.hot_joint))]} ${test.hot_c.toFixed(0)}` : 'Hottest –'} °C</span>
                    <span className="was1">Reached {plan?.stop_at_c ?? 60} °C</span>
                  </span>
                </li>
                <li className="ps tps tps2">
                  <span className="b">2</span>
                  <span>Fold and cool</span>
                  <span className="r">{plan?.cool_min ?? 20} min</span>
                </li>
              </ul>
              <p className="tfin">Done. Checking the numbers.</p>
            </div>
          </Assistant>
          <Assistant group="g-tstopped">
            <div className="card">
              <h3>Heat calibration stopped at {clock(test?.clock_s ?? 0)}</h3>
              <FoldBack s={s} />
            </div>
          </Assistant>
          <Assistant group="g-cert">
            {cert && (
              <>
                <p>
                  <b>{cert.passed ? 'The heat is measured.' : 'Heat calibration did not pass.'}</b> I fit it on {spanWords(cert.fit_spans)}, then predicted the rest.
                </p>
                <div className="card">
                  <div className="hd">
                    <span className="fc lk" title="Gate">
                      <I.FaceGate />
                    </span>
                    <h3 style={{ flex: 1 }}>{cert.passed ? 'Heat calibration passed' : 'Heat calibration failed'}</h3>
                  </div>
                  <ul className="checks">
                    <Check note={`${cert.warm_max_c.toFixed(1)} °C at most`}>Warming I didn't fit: off by {cert.warm_rmse_c.toFixed(1)} °C</Check>
                    <Check note={`${cert.cool_max_c.toFixed(1)} °C at most`}>Cooling I didn't fit: off by {cert.cool_rmse_c.toFixed(1)} °C</Check>
                    <Check>Needs under 1 °C, and 2 °C at most</Check>
                    {cert.generic && cert.generic.length > 0 && (
                      <Check note="they barely warmed">
                        Typical heat values kept for {cert.generic.map((joint) => JOINT_LABELS[Math.max(0, ARM_JOINTS.indexOf(joint))]).join(', ')}
                      </Check>
                    )}
                    <Check note="used from now on">Saved to desk-arm</Check>
                  </ul>
                  {cert.passed && !s.limit && (
                    <p className="auto">
                      <span className="spn" style={{ position: 'relative', display: 'block', width: 14, height: 14 }} />
                      <span>Learning {span(minutes)} next</span>
                    </p>
                  )}
                </div>
              </>
            )}
          </Assistant>
          <Assistant group="g-learn">
            <Steps
              steps={[
                { role: 'Setup', name: 'Practice worlds ready', detail: `your heat, stops at ${spec?.stop_at_c ?? 60} °C`, state: 'ok', seconds: 0 },
                {
                  role: 'Coach',
                  name: `Learning on ${learnPlace(s.host, s.learn.where)}`,
                  detail: `${plural(s.learn.worlds, 'arm', 'arms')} at once`,
                  state: s.learn.iteration > 0 || s.learn.finished ? 'ok' : 'run',
                  seconds: 0,
                },
              ]}
            />
            <LearnCard s={s} />
            {s.stage === 'learn' && s.learn.paused && !s.learn.finished && (
              <FixCard
                advice={s.advice}
                worlds={1000}
                other="Keep going as is"
                onOther={run('resume')}
                note={`Try that learns the lighter task from the start, then checks it in ${(1000).toLocaleString('en-US')} worlds.`}
              />
            )}
            {s.learn.finished && final && (
              <div className="lres">
                <p>
                  <b>
                    {final.held} of {final.of} test worlds held {span(minutes, true)}.
                  </b>{' '}
                  The hottest took a motor to {final.peak_c.toFixed(1)} °C{final.peak_c < (spec?.stop_at_c ?? 60) ? `, still under ${spec?.stop_at_c ?? 60} °C` : ''}.
                </p>
                {!gate.result && !s.learn.paused && (
                  <p className="auto">
                    <span className="spn" style={{ position: 'relative', display: 'block', width: 14, height: 14 }} />
                    <span>
                      {gate.of ? `Trying it in ${plural(gate.of, 'new world', 'new worlds')} · ${gate.done.toLocaleString('en-US')} done` : `Getting it ready for ${armWord}`}
                    </span>
                  </p>
                )}
                {!gate.result && s.learn.paused && (
                  <>
                    <p className="m">{s.learn.paused}</p>
                    <div className="btns">
                      <button className="go" type="button" onClick={run('resume')}>
                        Resume the check
                      </button>
                    </div>
                  </>
                )}
              </div>
            )}
            {gate.result && (
              <div className="lres">
                <p>
                  <b>
                    {gate.result.held.toLocaleString('en-US')} of {gate.result.of.toLocaleString('en-US')} worlds held {span(minutes, true)}.
                  </b>{' '}
                  The hottest room, {gate.result.hottest_room_c.toFixed(1)} °C, took the shoulder to {gate.result.hottest_peak_c.toFixed(1)} °C
                  {gate.result.hottest_peak_c < stopAt ? `, still under ${stopAt} °C` : ''}.{gateFailures(gate.result)}
                </p>
              </div>
            )}
          </Assistant>
          <Assistant group="g-ready">
            <div className="card">
              <div className="hd">
                <span className="fc lk" title="Gate">
                  <I.FaceGate />
                </span>
                <h3 style={{ flex: 1 }}>{gate.result && !gate.result.passed ? `Not ready for ${armWord}` : `Ready for ${armWord}`}</h3>
              </div>
              {failed ? (
                <ul className="checks">
                  <li>
                    <span className="x">
                      <I.StepFail />
                    </span>
                    <span>
                      Held {span(minutes)} in {failed.held.toLocaleString('en-US')} of {failed.of.toLocaleString('en-US')} sim worlds
                      {gateMisses(failed, stopAt).length > 0 && <span className="m"> {gateMisses(failed, stopAt).join(' · ')}</span>}
                    </span>
                  </li>
                </ul>
              ) : (
                <ul className="checks">
                  {gate.result && (
                    <Check note="rooms 20–32 °C, other weights, motors and supplies">
                      Held {span(minutes)} in {gate.result.held.toLocaleString('en-US')} of {gate.result.of.toLocaleString('en-US')} sim worlds
                    </Check>
                  )}
                  {gate.prediction && (
                    <Check note={`shoulder peaks at ${gate.prediction.peak_c.toFixed(1)} °C, ±${gate.prediction.band_c} °C${gate.commit ? ', sealed so it cannot change' : ''}`}>
                      Prediction saved before the run
                    </Check>
                  )}
                  <Check>Stops by itself at {stopAt} °C, under 10.5 V, if a motor stops answering, or 10° off the sim</Check>
                  <Check>Stop or Esc stops it any time</Check>
                  <li>
                    <span className="na">
                      <I.NotTried />
                    </span>
                    <span className="m">Not tried in the sim: a hand reaching in</span>
                  </li>
                </ul>
              )}
              {gate.result && !gate.result.passed ? (
                <p>
                  It needs {Math.ceil(gate.result.of * 0.99).toLocaleString('en-US')} of {gate.result.of.toLocaleString('en-US')} to hold {span(minutes)}, with no world at {stopAt}{' '}
                  °C. I won't run it on {armWord}.
                </p>
              ) : (
                spec && (
                  <p>
                    {s.arm.mode === 'real' ? 'Clamp the base and clear the desk. The arm' : 'The sim arm'} will lift {spec.cube_g} g, {spec.per_minute}{' '}
                    {spec.per_minute === 1 ? 'time' : 'times'} a minute, for {spec.minutes} minutes.
                  </p>
                )
              )}
              {failed && later !== s.job && (
                <FixCard
                  advice={s.advice}
                  worlds={failed.of}
                  other="Not now"
                  onOther={() => setLater(s.job)}
                  note={`Try that learns the lighter task, then checks it in ${failed.of.toLocaleString('en-US')} worlds again.`}
                />
              )}
              {gate.result?.passed && pressRun && (
                <button className="go wide" type="button" onClick={run('run_live')}>
                  <I.Lock />
                  Run on the arm
                </button>
              )}
            </div>
          </Assistant>
          {lv && (
            <Assistant group="g-live">
              <p>{s.arm.mode === 'real' ? 'Running on your arm.' : 'Running on the sim arm.'} I compare every move with the sim.</p>
              <ul className="lv">
                {lv.notes.slice(-6).map(([at, text]) => (
                  <li key={`${at}-${text}`}>
                    <time>{clock(at)}</time>
                    <span>{text}</span>
                  </li>
                ))}
                {s.stage === 'live' && lv.phase === 'run' && lv.shoulder_c !== null && (
                  <li className="now">
                    <time>{clock(lv.clock_s)}</time>
                    <span>
                      Shoulder {lv.shoulder_c.toFixed(0)} °C, {liveInBand ? 'inside the band' : 'outside the band'}.
                    </span>
                  </li>
                )}
                {lv.phase === 'fold' && (
                  <li className="now">
                    <time>{clock(lv.clock_s)}</time>
                    <span>Folding the arm.</span>
                  </li>
                )}
                {s.stage === 'live' && s.cooling && (
                  <li className="now" role="status">
                    <time>{clock(lv.clock_s)}</time>
                    <span>{s.cooling.text}</span>
                  </li>
                )}
              </ul>
            </Assistant>
          )}
          {lv && (
            <Assistant group="g-stopped">
              <div className="card">
                <h3>{lv.trip ? `Stopped by itself at ${clock(lv.clock_s)}` : `Stopped at ${clock(lv.clock_s)}`}</h3>
                <p>{lv.trip ? `${lv.trip.detail}. ` : ''}The arm is holding still where it was. Nothing else will move until you say so.</p>
                <div className="btns">
                  <button className="go" type="button" onClick={run('fold')}>
                    Fold it and turn off
                  </button>
                  {!lv.trip && (
                    <button className="quiet" type="button" onClick={run('resume')}>
                      Resume
                    </button>
                  )}
                </div>
              </div>
            </Assistant>
          )}
          {lv && (
            <Assistant group="g-done">
              <div className="card">
                <h3>{lv.cycle >= lv.of ? `Finished all ${spec?.minutes ?? Math.round(lv.total_s / 60)} minutes` : `Folded after ${clock(lv.clock_s)}`}</h3>
                <ul className="checks">
                  <Check note={gate.prediction ? `predicted ${gate.prediction.peak_c.toFixed(1)} °C, ±${gate.prediction.band_c} °C` : undefined}>
                    Shoulder peaked at {lv.peak_c.toFixed(0)} °C
                  </Check>
                  <Check>Joints stayed within {Math.max(...lv.worst_deg).toFixed(1)}° of the sim</Check>
                  <Check>Arm folded, motors off</Check>
                  <Check note="spec, stop rules, policy, prediction and this result">Saved as a job</Check>
                </ul>
                <button className="go wide" type="button" onClick={run('new')}>
                  Start another task
                </button>
              </div>
            </Assistant>
          )}
          {s.limit && (
            <Assistant group="g-limit">
              <p>
                <b>Learning did not start.</b> {s.limit.text}
              </p>
            </Assistant>
          )}
          {s.check && (
            <Assistant group="g-limit">
              <p>
                {s.check.state !== 'run' && <b>{s.check.state === 'fail' ? 'The arm did not move.' : 'Before it starts:'}</b>} {s.check.text}
              </p>
            </Assistant>
          )}
          {s.error && (
            <div className="msg err-msg">
              <div className="ab">
                <span className="who">
                  <I.Who />
                </span>
                <div className="err-body">
                  <p>{s.error}</p>
                  <button className="quiet" type="button" onClick={run('new')}>
                    New task
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
      <Composer s={s} pick={pick} problem={problem} setProblem={setProblem} />
      <div className="rz" role="separator" aria-orientation="vertical" aria-label="Resize the chat" tabIndex={0} onPointerDown={onResize} />
    </section>
  )
}
