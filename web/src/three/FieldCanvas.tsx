import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { onField } from '../store'
import type { FieldFrame } from '../types'
import { geomMatrix, HOT, Kinematics, loadScene, PRINTED, SERVO, WEIGHT } from './model'
import { createStage } from './stage'

const SIDE = 8
const SPACING = 0.38
const GRID_TURN = THREE.MathUtils.degToRad(-22.003)
const GRID_SHIFT = new THREE.Vector2(0.0075, -0.3406)
const ARM_YAW = THREE.MathUtils.degToRad(90 - 128)
const CAMERA = { elevation: THREE.MathUtils.degToRad(-31.109), distance: 3.8364, fov: 44.041, centre: new THREE.Vector2(0.1077, 0.429) }
const CYCLE_MS = 10000
const UPRIGHT = [0, -0.25, -1.21, 0, 0, 0.286]
const CUBE_HOME = new THREE.Vector3(0.24, 0, 0.016)
const LINE_REACH = 24
const LINE_COLOR = new THREE.Color().setRGB(0xc9 / 255, 0xc1 / 255, 0xb5 / 255, THREE.LinearSRGBColorSpace)
const TOP_FADE = 0.32
const BLOB_RADIUS = 0.085
const BLOB_ALPHA = 0.22
const HOT_SHARE = 0.85

function cell(index: number): THREE.Vector3 {
  const i = index % SIDE
  const j = Math.floor(index / SIDE)
  const local = new THREE.Vector2((i - (SIDE - 1) / 2) * SPACING, ((SIDE - 1) / 2 - j) * SPACING)
  local.rotateAround(new THREE.Vector2(), GRID_TURN).add(GRID_SHIFT)
  return new THREE.Vector3(local.x, local.y, 0)
}

function floorLines(): THREE.LineSegments {
  const points: number[] = []
  const major: number[] = []
  const count = Math.ceil(LINE_REACH / (SPACING / 2))
  for (let k = -count; k <= count; k += 1) {
    const at = k * (SPACING / 2) + SPACING / 4
    const strong = k % 2 === 0 ? 1 : 0
    points.push(at, -LINE_REACH, 0, at, LINE_REACH, 0, -LINE_REACH, at, 0, LINE_REACH, at, 0)
    major.push(strong, strong, strong, strong)
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3))
  geometry.setAttribute('major', new THREE.Float32BufferAttribute(major, 1))
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { color: { value: LINE_COLOR }, height: { value: 1 }, fade: { value: TOP_FADE } },
    vertexShader: 'attribute float major; varying float vMajor; void main() { vMajor = major; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader:
      'uniform vec3 color; uniform float height; uniform float fade; varying float vMajor; void main() { float fromTop = 1.0 - gl_FragCoord.y / height; float alpha = mix(0.45, 0.85, vMajor) * smoothstep(0.0, fade, fromTop); gl_FragColor = vec4(color, alpha); }',
  })
  const lines = new THREE.LineSegments(geometry, material)
  lines.rotation.z = GRID_TURN
  lines.position.set(GRID_SHIFT.x, GRID_SHIFT.y, 0.0005)
  lines.renderOrder = -2
  return lines
}

function blobTexture(): THREE.Texture {
  const size = 128
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const paint = canvas.getContext('2d') as CanvasRenderingContext2D
  const glow = paint.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2)
  glow.addColorStop(0, `rgba(28, 26, 23, ${BLOB_ALPHA})`)
  glow.addColorStop(1, 'rgba(28, 26, 23, 0)')
  paint.fillStyle = glow
  paint.fillRect(0, 0, size, size)
  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  return texture
}

function aim(camera: THREE.PerspectiveCamera) {
  const forward = new THREE.Vector3(0, Math.cos(CAMERA.elevation), Math.sin(CAMERA.elevation))
  camera.position.copy(forward).multiplyScalar(-CAMERA.distance)
  camera.lookAt(0, 0, 0)
  camera.fov = CAMERA.fov
}

function shiftCentre(camera: THREE.PerspectiveCamera) {
  camera.updateProjectionMatrix()
  camera.projectionMatrix.elements[8] = -CAMERA.centre.x
  camera.projectionMatrix.elements[9] = -CAMERA.centre.y
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
}

export function FieldCanvas({ label }: { label: string }) {
  const host = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const element = host.current
    if (!element) return
    let disposed = false
    let cleanup = () => {}
    loadScene().then((loaded) => {
      if (disposed) return
      const arms = SIDE * SIDE
      const kin = new Kinematics(loaded.info)
      const shoulderBody = loaded.info.bodies.find((b) => b.name === 'shoulder')?.id ?? -1
      const printed = new THREE.MeshLambertMaterial({ color: PRINTED })
      const servo = new THREE.MeshLambertMaterial({ color: 0xffffff })
      const parts = loaded.armGeoms.map(({ geom, geometry, servo: isServo }) => {
        const mesh = new THREE.InstancedMesh(geometry, isServo ? servo : printed, arms)
        mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
        mesh.frustumCulled = false
        if (isServo) for (let i = 0; i < arms; i += 1) mesh.setColorAt(i, SERVO)
        return { mesh, body: geom.body, offset: geomMatrix(geom), heats: isServo && geom.body === shoulderBody }
      })
      const half = loaded.cubeGeom?.size ?? [0.016, 0.016, 0.016]
      const cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(half[0] * 2, half[1] * 2, half[2] * 2), new THREE.MeshLambertMaterial({ color: WEIGHT }), arms)
      cubes.frustumCulled = false
      const bases = Array.from({ length: arms }, (_, i) => new THREE.Matrix4().makeRotationZ(ARM_YAW).setPosition(cell(i)))
      const blobs = new THREE.InstancedMesh(
        new THREE.CircleGeometry(BLOB_RADIUS, 32),
        new THREE.MeshBasicMaterial({ map: blobTexture(), transparent: true, depthWrite: false }),
        arms,
      )
      bases.forEach((base, i) => {
        blobs.setMatrixAt(i, new THREE.Matrix4().setPosition(new THREE.Vector3().setFromMatrixPosition(base).setZ(0.001)))
      })
      blobs.renderOrder = -1
      const lines = floorLines()
      const lineUniforms = (lines.material as THREE.ShaderMaterial).uniforms
      const scratch = new THREE.Matrix4()
      const cubeMatrix = new THREE.Matrix4()
      const warm = new THREE.Color()
      let frame: FieldFrame | null = null
      let shown = -1
      const q = new Float32Array(6)
      const stage = createStage(element, CAMERA.fov, (time) => {
        shiftCentre(stage.camera)
        lineUniforms.height.value = stage.renderer.domElement.height
        const frames = frame?.frames ?? 1
        const step = frame ? Math.floor(((time % CYCLE_MS) / CYCLE_MS) * frames) : 0
        if (step === shown) return
        shown = step
        for (let arm = 0; arm < arms; arm += 1) {
          const live = frame !== null && arm < frame.arms
          if (live && frame) {
            const at = (arm * frame.frames + step) * 6
            for (let j = 0; j < 6; j += 1) q[j] = frame.joints[at + j]
          } else {
            q.set(UPRIGHT)
          }
          const world = kin.solve(q)
          for (const part of parts) {
            scratch.multiplyMatrices(world[part.body], part.offset)
            part.mesh.setMatrixAt(arm, scratch.premultiply(bases[arm]))
          }
          if (live && frame) {
            const c = (arm * frame.frames + step) * 3
            cubeMatrix.makeTranslation(frame.cubes[c], frame.cubes[c + 1], frame.cubes[c + 2])
          } else {
            cubeMatrix.makeTranslation(CUBE_HOME)
          }
          cubes.setMatrixAt(arm, cubeMatrix.premultiply(bases[arm]))
        }
        for (const part of parts) part.mesh.instanceMatrix.needsUpdate = true
        cubes.instanceMatrix.needsUpdate = true
      })
      stage.renderer.shadowMap.enabled = false
      stage.scene.traverse((node) => {
        if (node instanceof THREE.DirectionalLight && node.parent === stage.scene) {
          node.castShadow = false
          node.position.applyAxisAngle(new THREE.Vector3(0, 0, 1), ARM_YAW)
        }
      })
      for (const part of parts) stage.scene.add(part.mesh)
      stage.scene.add(cubes, blobs, lines)
      aim(stage.camera)
      const stop = onField((next) => {
        frame = next
        shown = -1
        for (const part of parts) {
          if (!part.heats) continue
          for (let arm = 0; arm < arms; arm += 1) {
            if (arm >= next.arms) {
              part.mesh.setColorAt(arm, SERVO)
              continue
            }
            const room = next.temps[arm * 6]
            const share = next.alive[arm] === 0 ? 1 : Math.min(1, Math.max(0, (next.temps[arm * 6 + 1] - room) / Math.max(1, next.stopAt - room)))
            part.mesh.setColorAt(arm, warm.copy(SERVO).lerp(HOT, share * HOT_SHARE))
          }
          if (part.mesh.instanceColor) part.mesh.instanceColor.needsUpdate = true
        }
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
  }, [])

  return <div ref={host} className="gl-host" role="img" aria-label={label} />
}
