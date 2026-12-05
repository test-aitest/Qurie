import * as THREE from 'three'

export type Stage = {
  size: { value: THREE.Vector4 }
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  dispose: () => void
}

export const SCENE_ASPECT = 1.2

export type Framing = { scale: number; x: number; y: number }

export const HERO_FRAMING: Framing = { scale: 1, x: 0.5, y: 0.5 }

export function sceneBox(width: number, height: number, framing: Framing = HERO_FRAMING) {
  const h = Math.min(0.92 * height, height - 40) * framing.scale
  const w = h * SCENE_ASPECT
  return { left: width * framing.x - w / 2, top: height * framing.y - 0.46 * h, width: w, height: h }
}

export function createStage(host: HTMLElement, fov: number, onFrame: (time: number) => void, framing: Framing | null = null): Stage {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace
  renderer.toneMapping = THREE.NoToneMapping
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.VSMShadowMap
  renderer.domElement.className = 'sk-gl'
  host.appendChild(renderer.domElement)
  const size = { value: new THREE.Vector4(0, 0, 1, 1) }
  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(fov, 1, 0.01, 50)
  camera.up.set(0, 0, 1)
  scene.add(new THREE.AmbientLight(0xffffff, 0.22 * Math.PI))
  const head = new THREE.DirectionalLight(0xffffff, 0.16 * Math.PI)
  head.position.set(0, 0, 1)
  head.target.position.set(0, 0, 0)
  camera.add(head, head.target)
  scene.add(camera)
  const key = new THREE.DirectionalLight(new THREE.Color().setRGB(0.7, 0.69, 0.66, THREE.LinearSRGBColorSpace), Math.PI)
  key.position.set(0.35, -0.55, 0.76).multiplyScalar(2)
  key.castShadow = true
  key.shadow.mapSize.set(2048, 2048)
  key.shadow.camera.left = -0.6
  key.shadow.camera.right = 0.6
  key.shadow.camera.top = 0.6
  key.shadow.camera.bottom = -0.6
  key.shadow.radius = 10
  key.shadow.blurSamples = 16
  key.shadow.bias = -0.0004
  scene.add(key)
  const fill = new THREE.DirectionalLight(new THREE.Color().setRGB(0.22, 0.22, 0.23, THREE.LinearSRGBColorSpace), Math.PI)
  fill.position.set(-0.45, 0.25, 0.86).multiplyScalar(2)
  scene.add(fill)

  let visible = false
  let raf = 0
  const resize = () => {
    const { clientWidth, clientHeight } = host
    if (!clientWidth || !clientHeight) return
    renderer.setSize(clientWidth, clientHeight, false)
    const ratio = renderer.getPixelRatio()
    if (framing) {
      const box = sceneBox(clientWidth, clientHeight, framing)
      camera.aspect = SCENE_ASPECT
      camera.setViewOffset(box.width, box.height, -box.left, -box.top, clientWidth, clientHeight)
      size.value.set(box.left * ratio, (clientHeight - box.top - box.height) * ratio, box.width * ratio, box.height * ratio)
    } else {
      camera.clearViewOffset()
      camera.aspect = clientWidth / clientHeight
      size.value.set(0, 0, clientWidth * ratio, clientHeight * ratio)
    }
    camera.updateProjectionMatrix()
  }
  const sizer = new ResizeObserver(resize)
  sizer.observe(host)
  const seen = new IntersectionObserver((entries) => {
    visible = entries.some((entry) => entry.isIntersecting)
  })
  seen.observe(host)
  const loop = (time: number) => {
    raf = requestAnimationFrame(loop)
    const view = host.closest('.view')
    const shown = visible && (!view || getComputedStyle(view).visibility !== 'hidden')
    if (!shown) return
    onFrame(time)
    renderer.render(scene, camera)
  }
  raf = requestAnimationFrame(loop)
  resize()
  return {
    size,
    renderer,
    scene,
    camera,
    dispose: () => {
      cancelAnimationFrame(raf)
      sizer.disconnect()
      seen.disconnect()
      renderer.dispose()
      renderer.domElement.remove()
    },
  }
}

export function shadowFloor(stage: Stage, extent: number, z = 0): THREE.Mesh {
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(extent, extent), fadeAtEdges(new THREE.ShadowMaterial({ opacity: 0.12 }), stage.size))
  floor.position.z = z
  floor.receiveShadow = true
  floor.renderOrder = 1
  ;(floor.material as THREE.Material).depthWrite = false
  return floor
}

const DESK_FADE = `
  vec2 deskUv = (gl_FragCoord.xy - deskSize.xy) / deskSize.zw;
  deskUv.y = 1.0 - deskUv.y;
  float deskD = length((deskUv - vec2(0.5, 0.64)) / vec2(0.58, 0.52));
  gl_FragColor.a *= clamp((1.0 - deskD) / 0.45, 0.0, 1.0);
`

function fadeAtEdges<T extends THREE.Material>(material: T, size: { value: THREE.Vector4 }): T {
  material.transparent = true
  material.onBeforeCompile = (shader) => {
    shader.uniforms.deskSize = size
    shader.fragmentShader = `uniform vec4 deskSize;\n${shader.fragmentShader.replace('#include <dithering_fragment>', `#include <dithering_fragment>\n${DESK_FADE}`)}`
  }
  return material
}

const flat = (hex: number, size: { value: THREE.Vector4 }) =>
  fadeAtEdges(
    new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB(((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255, THREE.LinearSRGBColorSpace) }),
    size,
  )

export const DESK = { size: [0.45, 0.6, 0.02], center: [0.11, 0, -0.0124], top: -0.0024 }

export function desk(stage: Stage): THREE.Group {
  const group = new THREE.Group()
  const side = flat(0xded5c6, stage.size)
  const front = flat(0xd6ccbc, stage.size)
  const top = flat(0xede6da, stage.size)
  const slab = new THREE.Mesh(new THREE.BoxGeometry(DESK.size[0], DESK.size[1], DESK.size[2]), [front, front, side, side, top, top])
  slab.position.set(DESK.center[0], DESK.center[1], DESK.center[2])
  group.add(slab, shadowFloor(stage, 1.2, DESK.top + 0.0004))
  return group
}

export function mujocoColor(rgb: number[] | THREE.Color): THREE.Color {
  if (rgb instanceof THREE.Color) return new THREE.Color().setRGB(rgb.r, rgb.g, rgb.b, THREE.LinearSRGBColorSpace)
  return new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.LinearSRGBColorSpace)
}

export const HERO_CAMERA = { position: [0.60173, -0.53276, 0.38154], lookat: [0.17582, 0.01238, 0.12975], fov: 30, aspect: 1.2 }

export function aimHero(camera: THREE.PerspectiveCamera): void {
  camera.position.set(HERO_CAMERA.position[0], HERO_CAMERA.position[1], HERO_CAMERA.position[2])
  camera.lookAt(HERO_CAMERA.lookat[0], HERO_CAMERA.lookat[1], HERO_CAMERA.lookat[2])
}
