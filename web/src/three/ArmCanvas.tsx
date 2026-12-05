import { useEffect, useLayoutEffect, useRef } from 'react'
import * as THREE from 'three'
import { joinClasses } from '../format'
import { heatColor, MOTOR_NAMES, motorTip } from '../heat'
import { type Loop, loopFrame } from '../motion'
import { onArm } from '../store'
import { MATCH_POSE } from '../pose'
import { ARM_JOINTS, geomMatrix, gripOf, Kinematics, loadScene, PRINTED, SERVO, WEIGHT } from './model'
import { aimHero, createStage, desk, type Framing, HERO_CAMERA, HERO_FRAMING } from './stage'

type Still = { q: number[]; load: boolean }
type Heat = { joint: number; cooling: boolean }
type Motors = { temps: number[]; hot: number; cooling: boolean }
type Swing = { from: number[]; to: number[] }
type Props = {
  label: string
  target?: number[] | null
  callouts?: boolean
  skeleton?: boolean
  still?: Still | null
  framing?: Framing
  heat?: Heat | null
  motors?: Motors | null
  swing?: Swing | null
  loop?: Loop | null
}

const DELAYS = [0.4, 0.9, 1.3, 1.8, 2.2, 2.6]
const SWING_MS = 2600
const STILL_MOTION = '(prefers-reduced-motion: reduce)'

function swung(swing: Swing, time: number): number[] {
  const share = window.matchMedia(STILL_MOTION).matches ? 1 : (1 - Math.cos((2 * Math.PI * time) / SWING_MS)) / 2
  return swing.from.map((value, index) => value + (swing.to[index] - value) * share)
}

function looped(loop: Loop, time: number): { q: number[]; load: boolean; at: number[] | null } {
  const frame = window.matchMedia(STILL_MOTION).matches ? Math.floor(loop.joints.length / 2) : loopFrame(loop, time)
  return { q: loop.joints[frame], load: loop.load, at: loop.cubes[frame] ?? null }
}

const NEAR_LEFT = -0.35

function place(element: HTMLElement | null, point: THREE.Vector3) {
  if (!element) return
  element.style.left = `${((point.x + 1) * 50).toFixed(2)}%`
  element.style.top = `${((1 - point.y) * 50).toFixed(2)}%`
}

function tag(element: HTMLElement | null, point: THREE.Vector3) {
  place(element, point)
  element?.classList.toggle('tright', point.x < NEAR_LEFT)
}

export function ArmCanvas({
  label,
  target = null,
  callouts = false,
  skeleton = false,
  still = null,
  framing = HERO_FRAMING,
  heat = null,
  motors = null,
  swing = null,
  loop = null,
}: Props) {
  const host = useRef<HTMLDivElement>(null)
  const marks = useRef<(HTMLSpanElement | null)[]>([])
  const dots = useRef<(HTMLButtonElement | null)[]>([])
  const bones = useRef<SVGPolylineElement | null>(null)
  const under = useRef<SVGPolylineElement | null>(null)
  const heatTag = useRef<HTMLSpanElement | null>(null)
  const heatValue = useRef<HTMLElement | null>(null)
  const heatDot = useRef<HTMLElement | null>(null)
  const hotTag = useRef<HTMLSpanElement | null>(null)
  const targetRef = useRef(target)
  const stillRef = useRef(still)
  const heatRef = useRef(heat)
  const motorsRef = useRef(motors)
  const swingRef = useRef(swing)
  const loopRef = useRef(loop)
  useLayoutEffect(() => {
    targetRef.current = target
    stillRef.current = still
    heatRef.current = heat
    motorsRef.current = motors
    swingRef.current = swing
    loopRef.current = loop
  })

  useEffect(() => {
    const element = host.current
    if (!element) return
    let disposed = false
    let cleanup = () => {}
    loadScene().then((loaded) => {
      if (disposed) return
      const kin = new Kinematics(loaded.info)
      const ghostKin = new Kinematics(loaded.info)
      let q = MATCH_POSE
      let load: number[] | null = null
      let temps: number[] = []
      const grip = gripOf(loaded.info)
      const gripPoint = new THREE.Vector3().setFromMatrixPosition(grip.local)
      const printed = new THREE.MeshLambertMaterial({ color: PRINTED })
      const servo = new THREE.MeshLambertMaterial({ color: SERVO })
      const ghost = new THREE.MeshBasicMaterial({ color: 0x1c1a17, transparent: true, opacity: 0.1, depthWrite: false })
      const parts = loaded.armGeoms.map(({ geom, geometry, servo: isServo }) => {
        const mesh = new THREE.Mesh(geometry, isServo ? servo : printed)
        mesh.castShadow = true
        mesh.matrixAutoUpdate = false
        const shadow = new THREE.Mesh(geometry, ghost)
        shadow.matrixAutoUpdate = false
        shadow.visible = false
        return { mesh, shadow, body: geom.body, offset: geomMatrix(geom) }
      })
      const half = loaded.cubeGeom?.size ?? [0.016, 0.016, 0.016]
      const cube = new THREE.Mesh(new THREE.BoxGeometry(half[0] * 2, half[1] * 2, half[2] * 2), new THREE.MeshLambertMaterial({ color: WEIGHT }))
      cube.castShadow = true
      const anchors = ARM_JOINTS.map((name) => {
        const body = loaded.info.bodies.find((b) => b.joint?.name === name)
        return { body: body?.id ?? 0, at: new THREE.Vector3(...(body?.joint?.pos ?? [0, 0, 0])) }
      })
      const point = new THREE.Vector3()
      const held = new THREE.Matrix4()
      const stage = createStage(
        element,
        HERO_CAMERA.fov,
        (time) => {
          const looping = loopRef.current
          const framed = looping ? looped(looping, time) : null
          const pinned = framed ?? stillRef.current
          const moving = swingRef.current
          const world = kin.solve(moving ? swung(moving, time) : pinned ? pinned.q : q)
          for (const part of parts) part.mesh.matrix.multiplyMatrices(world[part.body], part.offset)
          const aim = targetRef.current
          if (aim) {
            const ghostWorld = ghostKin.solve(aim)
            for (const part of parts) {
              part.shadow.visible = true
              part.shadow.matrix.multiplyMatrices(ghostWorld[part.body], part.offset)
            }
          } else {
            for (const part of parts) part.shadow.visible = false
          }
          cube.visible = pinned ? pinned.load : load !== null
          if (cube.visible) {
            held.multiplyMatrices(world[grip.body], grip.local)
            cube.position.setFromMatrixPosition(held)
            cube.quaternion.setFromRotationMatrix(held)
            if (framed?.at) cube.position.set(framed.at[0], framed.at[1], framed.at[2])
          }
          const warm = heatRef.current
          if (warm && temps.length > warm.joint) {
            const hot = anchors[warm.joint]
            point.copy(hot.at).applyMatrix4(world[hot.body]).project(stage.camera)
            tag(heatTag.current, point)
            if (heatValue.current) heatValue.current.textContent = `${temps[warm.joint].toFixed(1)} °C`
            if (heatDot.current) heatDot.current.style.background = heatColor(temps[warm.joint])
          }
          const shown = motorsRef.current
          if (shown) {
            anchors.forEach((anchor, index) => {
              point.copy(anchor.at).applyMatrix4(world[anchor.body]).project(stage.camera)
              place(dots.current[index], point)
              if (index === shown.hot) tag(hotTag.current, point)
            })
          }
          if (skeleton && bones.current && under.current) {
            const points = anchors.slice(0, 5).map((anchor) => point.copy(anchor.at).applyMatrix4(world[anchor.body]).project(stage.camera).clone())
            points.push(point.copy(gripPoint).applyMatrix4(world[grip.body]).project(stage.camera).clone())
            const line = points.map((p) => `${((p.x + 1) * 500).toFixed(1)},${((1 - p.y) * 500).toFixed(1)}`).join(' ')
            bones.current.setAttribute('points', line)
            under.current.setAttribute('points', line)
          }
          if (callouts) {
            anchors.forEach((anchor, index) => {
              point.copy(anchor.at).applyMatrix4(world[anchor.body]).project(stage.camera)
              place(marks.current[index], point)
            })
          }
        },
        framing,
      )
      for (const part of parts) stage.scene.add(part.mesh, part.shadow)
      stage.scene.add(cube, desk(stage))
      aimHero(stage.camera)
      const stop = onArm((frame) => {
        q = frame.q
        load = frame.load
        temps = frame.temps
      })
      cleanup = () => {
        stop()
        stage.dispose()
      }
    })
    return () => {
      disposed = true
      cleanup()
    }
  }, [callouts, skeleton, framing])

  return (
    <div className="gl-frame">
      <div ref={host} className="gl-host" role="img" aria-label={label} />
      {heat && (
        <span ref={heatTag} className="tcall tleft">
          <span className="tval">
            <i ref={heatDot} className="tdot" />
            <b ref={heatValue}>–</b>
          </span>
          {heat.cooling ? `${MOTOR_NAMES[heat.joint]}, cooling` : MOTOR_NAMES[heat.joint]}
        </span>
      )}
      {motors && (
        <div className="mks">
          {MOTOR_NAMES.map((name, index) => {
            const celsius = motors.temps[index] ?? 0
            return (
              <button
                type="button"
                className={joinClasses('mk', index === motors.hot && 'hot')}
                aria-label={`${name} ${Math.round(celsius)} °C${index === motors.hot ? ', the hottest' : ''}`}
                key={name}
                ref={(dot) => {
                  dots.current[index] = dot
                }}
              >
                <i style={{ background: heatColor(celsius) }} />
                <span className="mtip" aria-hidden="true">
                  {motorTip(index, celsius)}
                </span>
              </button>
            )
          })}
          <span ref={hotTag} className={motors.cooling ? 'tcall tup' : 'tcall tleft'}>
            <b>{Math.round(motors.temps[motors.hot] ?? 0)} °C</b>
            {motors.cooling ? `${MOTOR_NAMES[motors.hot]}, cooling` : MOTOR_NAMES[motors.hot]}
          </span>
        </div>
      )}
      {skeleton && (
        <div className="cready">
          <svg className="bones" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
            <polyline ref={under} fill="none" stroke="#FFFFFF" strokeWidth="9" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
            <polyline ref={bones} fill="none" stroke="#1C1A17" strokeWidth="4" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
          </svg>
        </div>
      )}
      {callouts && (
        <div className="cfound">
          {MOTOR_NAMES.map((name, index) => (
            <span
              className="mcall"
              title={name}
              key={name}
              ref={(mark) => {
                marks.current[index] = mark
              }}
              style={{ animationDelay: `${DELAYS[index]}s` }}
            >
              <b>{index + 1}</b>
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
