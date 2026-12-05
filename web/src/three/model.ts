import * as THREE from 'three'
import { api, apiBytes } from '../api'

export type JointInfo = { name: string; type: 'hinge' | 'free' | 'slide' | 'ball'; axis: number[]; pos: number[] }
export type BodyInfo = { id: number; name: string; parent: number; pos: number[]; quat: number[]; joint: JointInfo | null }
export type GeomInfo = { body: number; type: string; size: number[]; pos: number[]; quat: number[]; rgba: number[]; mesh: number }
export type MeshInfo = { id: number; name: string; nvert: number; nface: number }
export type SiteInfo = { name: string; body: number; pos: number[]; quat: number[] }
export type SceneInfo = { bodies: BodyInfo[]; geoms: GeomInfo[]; meshes: MeshInfo[]; joints: string[]; sites: SiteInfo[] }

export const ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']

const linear = (r: number, g: number, b: number) => new THREE.Color().setRGB(r, g, b, THREE.LinearSRGBColorSpace)
export const PRINTED = linear(0.965, 0.958, 0.94)
export const SERVO = linear(0.115, 0.112, 0.108)
export const WEIGHT = linear(0.36, 0.36, 0.38)
export const HOT = linear(0x7a / 255, 0x14 / 255, 0x29 / 255)

export type LoadedScene = {
  info: SceneInfo
  geometries: Map<number, THREE.BufferGeometry>
  armGeoms: { geom: GeomInfo; geometry: THREE.BufferGeometry; servo: boolean }[]
  cubeGeom: GeomInfo | null
  cubeBody: number
}

let pending: Promise<LoadedScene> | null = null

function quat(wxyz: number[]): THREE.Quaternion {
  return new THREE.Quaternion(wxyz[1], wxyz[2], wxyz[3], wxyz[0])
}

async function load(): Promise<LoadedScene> {
  const info = await api<SceneInfo>('/scene')
  const used = new Set(info.geoms.filter((g) => g.type === 'mesh').map((g) => g.mesh))
  const geometries = new Map<number, THREE.BufferGeometry>()
  await Promise.all(
    [...used].map(async (id) => {
      const mesh = info.meshes[id]
      const buffer = await apiBytes(`/scene/mesh/${id}`)
      const positions = new Float32Array(buffer, 0, mesh.nvert * 3)
      const faces = new Uint32Array(buffer, mesh.nvert * 12, mesh.nface * 3)
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
      geometry.setIndex(new THREE.BufferAttribute(faces, 1))
      const flat = geometry.toNonIndexed()
      flat.computeVertexNormals()
      geometries.set(id, flat)
    }),
  )
  const cubeBody = info.bodies.find((b) => b.name === 'cube')?.id ?? -1
  const armGeoms = info.geoms
    .filter((g) => g.type === 'mesh' && g.body !== cubeBody)
    .map((geom) => ({ geom, geometry: geometries.get(geom.mesh) as THREE.BufferGeometry, servo: info.meshes[geom.mesh].name.startsWith('sts3215') }))
  const cubeGeom = info.geoms.find((g) => g.body === cubeBody) ?? null
  return { info, geometries, armGeoms, cubeGeom, cubeBody }
}

export function gripOf(info: SceneInfo): { body: number; local: THREE.Matrix4 } {
  const site = info.sites.find((s) => s.name === 'grip')
  if (!site) throw new Error('The scene has no grip site')
  return { body: site.body, local: new THREE.Matrix4().compose(new THREE.Vector3(...site.pos), quat(site.quat), new THREE.Vector3(1, 1, 1)) }
}

export function loadScene(): Promise<LoadedScene> {
  pending ??= load()
  return pending
}

export function geomMatrix(geom: GeomInfo): THREE.Matrix4 {
  return new THREE.Matrix4().compose(new THREE.Vector3(...geom.pos), quat(geom.quat), new THREE.Vector3(1, 1, 1))
}

export class Kinematics {
  readonly bodies: BodyInfo[]
  readonly local: THREE.Matrix4[]
  readonly qIndex: number[]
  readonly world: THREE.Matrix4[]
  private readonly rot = new THREE.Matrix4()
  private readonly shift = new THREE.Matrix4()
  private readonly back = new THREE.Matrix4()
  private readonly axis = new THREE.Vector3()

  constructor(info: SceneInfo) {
    this.bodies = info.bodies
    this.local = info.bodies.map((b) => new THREE.Matrix4().compose(new THREE.Vector3(...b.pos), quat(b.quat), new THREE.Vector3(1, 1, 1)))
    this.qIndex = info.bodies.map((b) => (b.joint?.type === 'hinge' ? ARM_JOINTS.indexOf(b.joint.name) : -1))
    this.world = info.bodies.map(() => new THREE.Matrix4())
  }

  solve(q: ArrayLike<number>, offset = 0): THREE.Matrix4[] {
    for (let i = 0; i < this.bodies.length; i += 1) {
      const body = this.bodies[i]
      const out = this.world[i]
      if (i === 0) {
        out.identity()
        continue
      }
      out.multiplyMatrices(this.world[body.parent], this.local[i])
      const index = this.qIndex[i]
      if (index >= 0 && body.joint) {
        const [px, py, pz] = body.joint.pos
        this.axis.set(body.joint.axis[0], body.joint.axis[1], body.joint.axis[2]).normalize()
        this.rot.makeRotationAxis(this.axis, q[offset + index])
        this.shift.makeTranslation(px, py, pz)
        this.back.makeTranslation(-px, -py, -pz)
        out.multiply(this.shift).multiply(this.rot).multiply(this.back)
      }
    }
    return this.world
  }
}
