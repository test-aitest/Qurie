import { ArmCanvas } from '../three/ArmCanvas'
import { FieldCanvas } from '../three/FieldCanvas'
import { JOINT_LABELS, MATCH_POSE } from '../pose'
import { ARM_JOINTS } from '../three/model'
import { HERO_FRAMING } from '../three/stage'
import { clock, joinClasses, plural, serverPlace, span } from '../format'
import { hottest, lineCss, MOTOR_NAMES, RAMP_FROM_C, RAMP_TO_C, rampCss } from '../heat'
import { choiceLoops, loopChip, loopOf } from '../motion'
import type { Snapshot } from '../types'
import { learnShare, roundsOn } from '../rounds'
import { HeatChart } from './HeatChart'
import * as I from './icons'

function LearnStrip({ s }: { s: Snapshot }) {
  const tests = s.learn.tests
  const of = tests[0]?.of ?? 64
  const last = tests[tests.length - 1]
  return (
    <div className="lq-strip">
      <div className="lq-sh">
        <b>Small tests</b>
        <span>
          held {span(s.spec?.minutes ?? 60, true)}, of {of} tries
        </span>
      </div>
      <ol>
        {Array.from({ length: 11 }, (_, m) => {
          const test = tests[m]
          const state = m < tests.length - 1 ? 'done' : m === tests.length - 1 ? 'sel' : 'next'
          const height = test ? Math.max(2, Math.round((test.held / test.of) * 34)) : 2
          return (
            <li className={state} key={m}>
              <span className="lq-cnt">{test ? test.held : ''}</span>
              <span className="lq-bv">
                <b className={test && test.held === 0 ? 'lq-hv zero' : 'lq-hv'} style={{ height }} />
                <b className="lq-dash" />
              </span>
              <span className="lq-pl">{m * 10}%</span>
            </li>
          )
        })}
      </ol>
      {last && (
        <span className="sr">
          Last test at {Math.round(last.at * 100)}%: {last.held} of {last.of}
        </span>
      )}
    </div>
  )
}

const TEST_FRAMING = { scale: 0.7, x: 0.34, y: 0.4 }

const TILE_FRAMING = { scale: 0.46, x: 0.5, y: 0.64 }

const LOOP_FRAMING = { scale: 0.5, x: 0.5, y: 0.64 }

const OFF_SIM_DEG = 10

export function Preview({ s }: { s: Snapshot }) {
  const test = s.test
  const cert = s.cert
  const plan = s.heat_plan
  const loop = loopOf(s)
  const choices = choiceLoops(s)
  const tests = s.learn.tests
  const last = tests[tests.length - 1]
  const armLabel = s.arm.mode === 'real' ? 'Your arm' : 'Sim arm'
  const speedNote = s.arm.mode === 'sim' ? (s.arm.speed > 1 ? ` · ${s.arm.speed}× speed` : ' · real time') : ''
  const learning = s.stage === 'learn' && !s.learn.finished
  const stalled = learning && Boolean(s.learn.paused)
  const rounds = roundsOn(s) ? s.rounds : undefined
  const share = Math.round(learnShare(s) * 100)
  const hot = test?.temps_c.length ? hottest(test.temps_c) : Math.max(0, ARM_JOINTS.indexOf(test?.hot_joint ?? ''))
  const hotName = MOTOR_NAMES[hot] ?? 'Shoulder'
  const ok = <i className="dot good" />
  const spec = s.spec
  const prediction = s.gate.prediction
  const lv = s.live
  const ended = s.stage === 'done'
  const gaps = lv ? (ended ? lv.worst_deg : lv.now_deg) : []
  const worstNow = Math.max(0, ...gaps)
  const inBand = !lv || lv.shoulder_c === null || lv.predicted_c === null || Math.abs(lv.shoulder_c - lv.predicted_c) <= (prediction?.band_c ?? 2) + 0.5
  return (
    <section className="pv" aria-label="Simulation">
      <div className="pvbar">
        <div className="seg" role="tablist">
          <span className="v-arm">
            <I.SegArm />
            Your arm
          </span>
          <span className="v-sim">
            <I.SegSim />
            Sim
          </span>
        </div>
        <span className="sp" />
        <span className="eng">
          <i className={learning ? 'dot busy' : 'dot good'} />
          MuJoCo 4.1 · {serverPlace(s.host)}
        </span>
      </div>
      <div className="stage">
        <div className="view connect">
          <div className="floor" />
          <ArmCanvas label="The SO-101 in the sim, following the arm" callouts skeleton target={s.stage === 'pose' ? MATCH_POSE : null} />
          <span className="chip" style={{ left: 16, top: 16 }}>
            <span className="cpk">Model from MuJoCo Menagerie</span>
            <span className="cf">
              <I.SegArm />
              {s.arm.motors ?? 6} of 6 motors{s.arm.volts ? ` · ${s.arm.volts.toFixed(1)} V` : ''}
            </span>
            <span className="cp">
              {ok}
              {armLabel}, live · target pose faded
            </span>
            <span className="cr">
              {ok}
              {s.arm.mode === 'real' ? 'Following your hand' : 'Sim arm, live'}
            </span>
          </span>
          <span className="chip keyc" style={{ right: 16, top: 16 }}>
            <i className="ln" />
            {s.arm.mode === 'real' ? 'Your real arm' : 'Sim arm, read over the bus'}
            <i className="sq" />
            Sim
          </span>
        </div>
        <div className="view sim">
          <div className="floor" />
          {choices.length > 0 ? (
            <div className="mtiles">
              {choices.map((choice) => (
                <div className="mtile" key={choice.id}>
                  <ArmCanvas label={`The arm in the sim, doing choice ${choice.chip}`} loop={choice.loop} framing={TILE_FRAMING} />
                  <span className="chip" style={{ left: 12, top: 12 }}>
                    {choice.chip}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <ArmCanvas
              label={loop ? 'The arm in the sim, doing the proposed motion' : `The arm in the sim, doing the ${plan?.agreed ? 'agreed' : 'task'} motion for heat calibration`}
              still={plan?.keyframes.length ? { q: plan.keyframes[Math.floor(plan.keyframes.length / 2)], load: plan.cube_g > 0 } : { q: MATCH_POSE, load: false }}
              loop={loop}
              framing={loop || plan?.agreed ? LOOP_FRAMING : undefined}
            />
          )}
          <span className="chip planc" style={{ left: 16, top: 16 }}>
            {plan
              ? `${plan.agreed ? 'Agreed' : 'Task'} motion${plan.cube_g ? ` · ${plan.cube_g} g` : ''} · ${plan.per_minute} a minute`
              : s.error
                ? 'Waiting for a task it can read'
                : 'Building your world'}
          </span>
          {s.stage === 'motion' && (
            <span className="chip motc" style={{ left: 16, top: 16 }}>
              {loopChip(s)}
            </span>
          )}
        </div>
        <div className="view lt">
          <div className="lq">
            <LearnStrip s={s} />
            <div className="lq-th">
              <h3>{stalled ? `Paused at ${share}%` : 'Learning in the sim'}</h3>
              <span>
                {stalled
                  ? s.learn.paused
                  : `${rounds?.round ? `${rounds.final ? 'Final round' : `Round ${rounds.round}`} · ` : ''}${plural(s.learn.worlds, 'arm', 'arms')} try ${span(s.spec?.minutes ?? 60)} at once${last ? ` · last test at ${Math.round(last.at * 100)}%: ${last.held} of ${last.of} held it` : ''}`}
              </span>
            </div>
            <div className="lq-wv">
              <span className="lq-chip">
                <i className={stalled ? 'dot still' : 'dot'} />
                {s.learn.finished ? 'Learned' : `${stalled ? 'Paused' : 'Learning'} · ${share}%`}
              </span>
              <span className="lq-chip r">
                step {s.learn.iteration} of {s.learn.of || 60}
                {s.learn.per_iteration_s && s.learn.round_sim_s ? ` · 1 h = ${((s.learn.per_iteration_s * 3600) / s.learn.round_sim_s).toFixed(0)} s` : ''}
              </span>
              <div className="lq-wd lq-gl">
                <FieldCanvas label="64 arms from the latest small test, each in its own world. Arms that stopped at the heat limit show a deep red shoulder." />
              </div>
            </div>
          </div>
        </div>
        <div className="view test">
          <div className="floor" />
          <ArmCanvas
            label={`The arm repeating the ${plan?.agreed ? 'agreed' : 'task'} motion for heat calibration`}
            framing={TEST_FRAMING}
            motors={test?.temps_c.length ? { temps: test.temps_c, hot, cooling: test.phase === 'cool' || test.phase === 'done' } : null}
          />
          <span className="chip" style={{ left: 16, top: 16 }}>
            <i className="dot recd" />
            <span className="cw1">{s.arm.mode === 'real' ? 'Your real arm, live over USB' : `Sim arm${speedNote}`}</span>
            <span className="cw2">Resting to cool · {plan?.cool_min ?? 20} min</span>
            <span className="cw3">Rested {plan?.cool_min ?? 20} min, cooled</span>
          </span>
          {test && (
            <span className="chip tsc" style={{ left: 16, top: 54 }}>
              <span>Motor temperature</span>
              <span className="tsn">{RAMP_FROM_C}</span>
              <i className="tbar" style={{ background: rampCss() }} />
              <span className="tsn">{RAMP_TO_C} °C</span>
            </span>
          )}
          <div className="hcard">
            <div className="hd">
              <h4 style={{ flex: 1 }}>Hottest motor, heat calibration</h4>
              {cert?.passed && (
                <span className="pass">
                  <I.Check />
                  Passed
                </span>
              )}
            </div>
            <HeatChart
              name={hotName}
              series={test?.series ?? []}
              predicted={cert?.predicted ?? null}
              fitSpans={cert?.fit_spans ?? []}
              stopAt={plan?.stop_at_c ?? 60}
              foldAt={test?.stopped_s ?? null}
              totalS={Math.max(test?.clock_s ?? 0, (test?.stopped_s ?? 1800) + (plan?.cool_min ?? 20) * 60)}
              passed={Boolean(cert?.passed)}
              label={`${hotName} temperature during heat calibration. The ${hotName.toLowerCase()} is the hottest of the 6 motors. It warms to ${plan?.stop_at_c ?? 60} degrees, then the arm rests and cools.`}
            />
            <p className="src tsrc">
              {test && <i className="tgsw" style={{ background: lineCss() }} />}
              {test ? `${hotName} (hottest), read from the motor every second` : 'Read from the motor every second'}
            </p>
            <div className="lg lgc">
              <span>
                <i className="tgsw" style={{ background: lineCss() }} />
                {hotName} (hottest), {armLabel.toLowerCase()}
              </span>
              {cert?.passed && (
                <>
                  <span>
                    <i className="dash" />
                    Sim, predicted
                  </span>
                  <span>
                    <i className="sw" />
                    Used to fit
                  </span>
                </>
              )}
            </div>
          </div>
        </div>
        <div className="view ship">
          <div className="floor" />
          <ArmCanvas label="The arm, ready to run the learned lift" framing={prediction ? TEST_FRAMING : HERO_FRAMING} />
          <span className="chip" style={{ left: 16, top: 16 }}>
            {prediction && spec
              ? `${s.arm.mode === 'real' ? 'Your arm' : 'Sim'} · room ${prediction.room_c.toFixed(0)} °C · ${spec.cube_g} g`
              : `Learned${last ? ` · ${last.held} of ${last.of} test worlds held ${span(s.spec?.minutes ?? 60)}` : ''}`}
          </span>
          {prediction && spec && s.gate.result?.passed !== false && (
            <div className="hcard">
              <div className="hd">
                <h4 style={{ flex: 1 }}>Shoulder, the next {spec.minutes} minutes</h4>
              </div>
              <HeatChart
                name="Shoulder"
                series={[]}
                predicted={prediction.series}
                fitSpans={[]}
                stopAt={spec.stop_at_c}
                foldAt={null}
                totalS={spec.minutes * 60}
                passed
                band={prediction.band_c}
                label={`Predicted shoulder temperature for the next ${spec.minutes} minutes, peaking at ${prediction.peak_c.toFixed(1)} degrees, plus or minus ${prediction.band_c}.`}
              />
              <div className="lg lgc">
                <span>
                  <i className="dash" />
                  Sim, predicted
                </span>
                <span>
                  <i className="sw2" />±{prediction.band_c} °C
                </span>
              </div>
            </div>
          )}
        </div>
        <div className="view live">
          <div className="floor" />
          <ArmCanvas
            label="The arm running the learned lift"
            framing={TEST_FRAMING}
            heat={lv ? { joint: ARM_JOINTS.indexOf('shoulder_lift'), cooling: lv.phase === 'fold' || lv.phase === 'done' } : null}
          />
          <span className="chip" style={{ left: 16, top: 16 }}>
            <span className="c-live">
              <i className="dot rec" />
              {s.arm.mode === 'real' ? 'Live on your arm' : `Sim arm${speedNote}`}
            </span>
            <span className="c-stop">
              <i className="dot off" />
              Stopped, holding still
            </span>
            <span className="c-done">
              {ok}
              {lv && lv.cycle >= lv.of ? 'Finished' : 'Folded'} · {clock(lv?.clock_s ?? 0)}
            </span>
          </span>
          {lv && (
            <aside className="lcard" aria-label="How the arm compares with the sim">
              <div className="lh">
                <span className={joinClasses('okb', worstNow >= OFF_SIM_DEG / 2 && 'warnb')}>{worstNow >= OFF_SIM_DEG / 2 ? <I.Warn /> : <I.Check />}</span>
                <span>
                  <b>{worstNow < OFF_SIM_DEG / 2 ? 'Matches the sim' : 'Drifting from the sim'}</b>
                  <span>
                    {ended ? `All 6 joints stayed within ${worstNow.toFixed(1)}°` : `All 6 joints within ${Math.max(0.1, Math.ceil(worstNow * 10) / 10).toFixed(1)}°`}, stops at{' '}
                    {OFF_SIM_DEG}°
                  </span>
                </span>
              </div>
              <ul className="jl">
                {JOINT_LABELS.map((name, index) => {
                  const gap = gaps[index] ?? 0
                  const over = gap >= OFF_SIM_DEG / 2
                  return (
                    <li key={name} className={over ? 'jwarn' : undefined}>
                      <span>{name}</span>
                      <span className="jb">
                        <i style={{ width: `${Math.min(100, (gap / OFF_SIM_DEG) * 100).toFixed(1)}%` }} />
                        <em />
                      </span>
                      <span className="jv">
                        {over && <span className="jw">over </span>}
                        {gap.toFixed(1)}°
                      </span>
                    </li>
                  )
                })}
              </ul>
              <div className="lh2">
                <b>Shoulder {s.stage === 'done' ? lv.peak_c.toFixed(0) : (lv.shoulder_c ?? prediction?.room_c ?? 25).toFixed(0)} °C</b>
                <span className="c-live">{inBand ? 'inside the band' : 'outside the band'}</span>
                <span className="c-done">peak, predicted {prediction?.peak_c.toFixed(1)}</span>
              </div>
              <HeatChart
                name="Shoulder"
                series={lv.series}
                predicted={prediction?.series ?? null}
                fitSpans={[]}
                stopAt={spec?.stop_at_c ?? 60}
                foldAt={null}
                totalS={lv.total_s}
                passed
                band={prediction?.band_c ?? 0}
                label={`Shoulder temperature on the arm so far, ${inBand ? 'inside' : 'outside'} the predicted band.`}
              />
              <div className="lg lgc">
                <span>
                  <i className="tgsw" style={{ background: lineCss() }} />
                  Shoulder, {armLabel.toLowerCase()}
                </span>
                <span>
                  <i className="dash" />
                  Sim, predicted
                </span>
                {(prediction?.band_c ?? 0) > 0 && (
                  <span>
                    <i className="sw2" />±{prediction?.band_c} °C
                  </span>
                )}
              </div>
            </aside>
          )}
          {lv && (
            <div className="tl">
              <span className="clock" style={{ background: 'transparent', padding: 0 }}>
                {clock(lv.clock_s)}
              </span>
              <span className="track">
                <i style={{ width: `${Math.min(100, (lv.clock_s / lv.total_s) * 100).toFixed(2)}%` }} />
                <b style={{ left: `${Math.min(100, (lv.clock_s / lv.total_s) * 100).toFixed(2)}%` }} />
              </span>
              <span className="clock">{clock(lv.total_s)}</span>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
