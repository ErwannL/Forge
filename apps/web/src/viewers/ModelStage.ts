import {
  ACESFilmicToneMapping,
  AnimationMixer,
  Box3,
  DirectionalLight,
  DoubleSide,
  Mesh,
  MeshBasicMaterial,
  MeshNormalMaterial,
  PerspectiveCamera,
  PMREMGenerator,
  Scene,
  SRGBColorSpace,
  Spherical,
  TextureLoader,
  Vector3,
  WebGLRenderer,
  type AnimationAction,
  type AnimationClip,
  type Material,
  type MeshStandardMaterial,
  type Object3D,
  type WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

import { SOLID_BACKGROUNDS, STUDIO_GRADIENT, type Background } from './backgrounds';
import { ContactShadow } from './contactShadow';
import {
  animatedBounds,
  boundsOf,
  framingDistance,
  materialsOf,
  measureModel,
  texturesOf,
  type ModelStats,
} from './modelStats';

export type Shading = 'lit' | 'unlit' | 'normals';

export interface LoadedModel {
  stats: ModelStats;
  clips: string[];
}

/** WebGL is missing or was refused by the browser. */
export class WebGLUnavailableError extends Error {}

const VIEW_DIRECTION = new Vector3(0.62, 0.42, 1).normalize();
const FIELD_OF_VIEW = 32;
const ROTATION_SPEED = 1.6;

/**
 * The 3D scene behind the viewer. It draws only when something changes: a still model costs no
 * GPU time and no battery.
 */
export class ModelStage {
  readonly canvas: HTMLCanvasElement;
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(FIELD_OF_VIEW, 1, 0.01, 100);
  private readonly controls: OrbitControls;
  private readonly environment: WebGLRenderTarget;
  private readonly wire = new MeshBasicMaterial({
    wireframe: true,
    transparent: true,
    opacity: 0.55,
    color: 0x1d2430,
    toneMapped: false,
  });
  private readonly normals = new MeshNormalMaterial({ side: DoubleSide });
  private readonly unlit = new Map<Material, MeshBasicMaterial>();
  private readonly original = new Map<Mesh, Material | Material[]>();
  private readonly resizer: ResizeObserver;
  private readonly watcher: IntersectionObserver;
  private root: Object3D | null = null;
  private bounds = new Box3();
  /** What the camera must show: the model and the reach of its animations. */
  private framed = new Box3();
  private shadow: ContactShadow | null = null;
  private shadowStale = true;
  private mixer: AnimationMixer | null = null;
  private clips: AnimationClip[] = [];
  private action: AnimationAction | null = null;
  private shading: Shading = 'lit';
  private wireframe = false;
  private frame = 0;
  private lastTime = 0;
  private visible = true;
  private disposed = false;

  constructor(
    private readonly host: HTMLElement,
    private readonly onLost: () => void,
  ) {
    try {
      this.renderer = new WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      throw new WebGLUnavailableError();
    }
    this.canvas = this.renderer.domElement;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.autoClear = false;
    this.renderer.toneMapping = ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.74;

    const pmrem = new PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.environment = pmrem.fromScene(room, 0.03);
    room.dispose();
    pmrem.dispose();
    this.scene.environment = this.environment.texture;
    this.scene.environmentIntensity = 0.85;
    // Turns the brightest panel of the room towards the default view.
    this.scene.environmentRotation.y = 5.5;
    const key = new DirectionalLight(0xfff4e6, 1.2);
    key.position.set(2.5, 4, 3);
    this.scene.add(key);

    this.wire.onBeforeCompile = (shader) => {
      // Lines ignore polygon offset, so they are pulled towards the camera here.
      shader.vertexShader = shader.vertexShader.replace(
        /\}\s*$/,
        'gl_Position = projectionMatrix * vec4(mvPosition.xyz * 0.9975, 1.0);\n}',
      );
    };

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.autoRotateSpeed = ROTATION_SPEED;
    // A plain wheel scrolls the page until the model is selected.
    this.controls.enableZoom = false;
    this.controls.addEventListener('change', this.invalidate);

    this.canvas.tabIndex = 0;
    this.canvas.style.touchAction = 'pan-y';
    this.canvas.addEventListener('pointerdown', this.focusCanvas, { capture: true });
    this.canvas.addEventListener('focus', this.updateZoom);
    this.canvas.addEventListener('blur', this.updateZoom);
    this.canvas.addEventListener('wheel', this.onWheel, { capture: true, passive: true });
    this.canvas.addEventListener('keydown', this.onKeyDown);
    this.canvas.addEventListener('webglcontextlost', this.onContextLost);
    host.append(this.canvas);

    this.resizer = new ResizeObserver(this.resize);
    this.resizer.observe(host);
    this.watcher = new IntersectionObserver(([entry]) => {
      this.visible = entry?.isIntersecting ?? true;
      this.invalidate();
    });
    this.watcher.observe(host);
    this.resize();
  }

  async load(data: ArrayBuffer): Promise<LoadedModel> {
    const loader = new GLTFLoader();
    loader.register((parser) => {
      // The default bitmap loader fetches blob: URLs, which the site's CSP (connect-src 'self')
      // refuses; image elements are allowed to show them.
      parser.textureLoader = new TextureLoader(parser.options.manager);
      return { name: 'forge_image_textures' };
    });
    const gltf = await loader.parseAsync(data, '');
    if (this.disposed) {
      disposeObject(gltf.scene);
      throw new DOMException('Viewer closed', 'AbortError');
    }
    this.root = gltf.scene;
    let hasNormals = true;
    this.root.traverse((object) => {
      if (!(object instanceof Mesh)) return;
      const mesh = object as Mesh;
      this.original.set(mesh, mesh.material);
      if (!mesh.geometry.getAttribute('normal')) hasNormals = false;
      for (const material of materialsOf(mesh)) {
        for (const texture of texturesOf(material)) {
          texture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
        }
      }
    });
    this.normals.flatShading = !hasNormals;
    this.scene.add(this.root);
    this.bounds = boundsOf(this.root);
    this.shadow = new ContactShadow(this.bounds);
    this.clips = gltf.animations;
    if (this.clips.length > 0) this.mixer = new AnimationMixer(this.root);
    this.framed = this.mixer
      ? animatedBounds(this.root, this.mixer, this.clips, this.bounds)
      : this.bounds;
    this.resetView();
    return {
      stats: measureModel(this.root, this.bounds),
      clips: this.clips.map((clip, index) => clip.name || `Animation ${index + 1}`),
    };
  }

  resetView(): void {
    const size = this.framed.getSize(new Vector3());
    const largest = Math.max(size.x, size.y, size.z, 1e-6);
    const aspect = this.camera.aspect;
    const distance = framingDistance(size, VIEW_DIRECTION, FIELD_OF_VIEW, aspect) * 1.12;
    this.framed.getCenter(this.controls.target);
    this.camera.position.copy(this.controls.target).addScaledVector(VIEW_DIRECTION, distance);
    this.camera.near = largest / 200;
    this.camera.far = distance * 12;
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = largest * 0.05;
    this.controls.maxDistance = distance * 5;
    this.controls.update();
    this.invalidate();
  }

  setShading(shading: Shading): void {
    this.shading = shading;
    for (const [mesh, material] of this.original) {
      if (shading !== 'unlit') mesh.material = material;
      else if (Array.isArray(material)) mesh.material = material.map((one) => this.unlitOf(one));
      else mesh.material = this.unlitOf(material);
    }
    this.invalidate();
  }

  setWireframe(enabled: boolean): void {
    this.wireframe = enabled;
    this.invalidate();
  }

  setAutoRotate(enabled: boolean): void {
    this.controls.autoRotate = enabled;
    this.invalidate();
  }

  /** Lines must stay readable on any background. */
  setBackground(background: Background): void {
    this.wire.color.set(background === 'dark' ? 0xe8ecf4 : 0x1d2430);
    this.invalidate();
  }

  /** Selects a clip and plays or freezes it. */
  setAnimation(index: number, playing: boolean): void {
    const clip = this.clips[index];
    if (!this.mixer || !clip) return;
    const next = this.mixer.clipAction(clip);
    if (this.action !== next) {
      this.action?.stop();
      next.reset().play();
      this.action = next;
    }
    next.paused = !playing;
    this.mixer.update(0);
    this.shadowStale = true;
    this.invalidate();
  }

  /** PNG at screen resolution; the checkerboard stands for a transparent background. */
  screenshot(background: Background): Promise<Blob | null> {
    this.draw();
    const { width, height } = this.canvas;
    const output = document.createElement('canvas');
    output.width = width;
    output.height = height;
    const context = output.getContext('2d');
    if (!context) return Promise.resolve(null);
    if (background === 'studio') {
      const radius = Math.hypot(width, height) / 2;
      const gradient = context.createRadialGradient(
        width / 2,
        height * 0.45,
        0,
        width / 2,
        height * 0.45,
        radius,
      );
      gradient.addColorStop(0, STUDIO_GRADIENT[0]);
      gradient.addColorStop(0.75, STUDIO_GRADIENT[1]);
      context.fillStyle = gradient;
      context.fillRect(0, 0, width, height);
    } else if (background !== 'checker') {
      context.fillStyle = SOLID_BACKGROUNDS[background];
      context.fillRect(0, 0, width, height);
    }
    context.drawImage(this.canvas, 0, 0);
    return new Promise((resolve) => output.toBlob(resolve, 'image/png'));
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frame);
    this.resizer.disconnect();
    this.watcher.disconnect();
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.controls.dispose();
    this.mixer?.stopAllAction();
    if (this.root) {
      for (const [mesh, material] of this.original) mesh.material = material;
      disposeObject(this.root);
      this.mixer?.uncacheRoot(this.root);
    }
    for (const material of this.unlit.values()) material.dispose();
    this.wire.dispose();
    this.normals.dispose();
    this.shadow?.dispose();
    this.environment.dispose();
    this.renderer.dispose();
    // Browsers keep about sixteen contexts: free this one now instead of at garbage collection.
    this.renderer.forceContextLoss();
    this.canvas.remove();
  }

  private readonly invalidate = (): void => {
    if (this.frame || this.disposed || !this.visible) return;
    this.frame = requestAnimationFrame(this.tick);
  };

  private readonly tick = (time: number): void => {
    this.frame = 0;
    // After an idle period the first step must not jump.
    const delta = Math.min(0.05, Math.max(0, (time - this.lastTime) / 1000));
    this.lastTime = time;
    const animating = this.mixer !== null && this.action !== null && !this.action.paused;
    if (animating) {
      this.mixer?.update(delta);
      this.shadowStale = true;
    }
    const moving = this.controls.update(delta);
    this.draw();
    if (moving || animating || this.controls.autoRotate) this.invalidate();
  };

  private draw(): void {
    const { renderer, scene, camera } = this;
    renderer.setRenderTarget(null);
    if (this.shadow && this.shading === 'lit' && this.shadowStale) {
      this.shadow.render(renderer, scene);
      this.shadowStale = false;
    }
    renderer.clear();
    if (this.shadow && this.shading === 'lit') renderer.render(this.shadow.scene, camera);
    scene.overrideMaterial = this.shading === 'normals' ? this.normals : null;
    renderer.render(scene, camera);
    if (this.wireframe) {
      scene.overrideMaterial = this.wire;
      renderer.render(scene, camera);
    }
    scene.overrideMaterial = null;
  }

  private readonly resize = (): void => {
    const width = Math.max(1, this.host.clientWidth);
    const height = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    // Drawn in the same task: resizing clears the canvas and would flash otherwise.
    if (this.root) this.draw();
  };

  private unlitOf(material: Material): MeshBasicMaterial {
    let basic = this.unlit.get(material);
    if (!basic) {
      const source = material as MeshStandardMaterial;
      basic = new MeshBasicMaterial({
        color: source.color ?? 0xffffff,
        map: source.map ?? null,
        vertexColors: source.vertexColors,
        side: source.side,
        transparent: source.transparent,
        opacity: source.opacity,
        alphaTest: source.alphaTest,
        toneMapped: false,
      });
      if (basic.map) basic.map.colorSpace = SRGBColorSpace;
      this.unlit.set(material, basic);
    }
    return basic;
  }

  private readonly focusCanvas = (): void => this.canvas.focus({ preventScroll: true });

  private readonly updateZoom = (): void => {
    this.controls.enableZoom = document.activeElement === this.canvas;
  };

  private readonly onWheel = (event: WheelEvent): void => {
    this.controls.enableZoom =
      event.ctrlKey || event.metaKey || document.activeElement === this.canvas;
  };

  private readonly onContextLost = (event: Event): void => {
    event.preventDefault();
    this.onLost();
  };

  private readonly onKeyDown = (event: KeyboardEvent): void => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const turn = (theta: number, phi: number, zoom = 1) => {
      const offset = this.camera.position.clone().sub(this.controls.target);
      const spherical = new Spherical().setFromVector3(offset);
      spherical.theta += theta;
      spherical.phi += phi;
      spherical.radius = Math.min(
        this.controls.maxDistance,
        Math.max(this.controls.minDistance, spherical.radius * zoom),
      );
      spherical.makeSafe();
      this.camera.position.copy(this.controls.target).add(offset.setFromSpherical(spherical));
    };
    const actions: Record<string, () => void> = {
      ArrowLeft: () => turn(-0.15, 0),
      ArrowRight: () => turn(0.15, 0),
      ArrowUp: () => turn(0, -0.12),
      ArrowDown: () => turn(0, 0.12),
      '+': () => turn(0, 0, 0.88),
      '=': () => turn(0, 0, 0.88),
      '-': () => turn(0, 0, 1.14),
      '0': () => this.resetView(),
    };
    const action = actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
    this.invalidate();
  };
}

function disposeObject(root: Object3D): void {
  root.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    const mesh = object as Mesh;
    mesh.geometry.dispose();
    for (const material of materialsOf(mesh)) {
      for (const texture of texturesOf(material)) texture.dispose();
      material.dispose();
    }
    (mesh as { skeleton?: { dispose: () => void } }).skeleton?.dispose();
  });
}
