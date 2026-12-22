import {
  DoubleSide,
  Mesh,
  MeshBasicMaterial,
  MeshDepthMaterial,
  OrthographicCamera,
  PlaneGeometry,
  Scene,
  ShaderMaterial,
  WebGLRenderTarget,
  type Box3,
  type WebGLRenderer,
} from 'three';

const TEXTURE_SIZE = 512;
const BLUR_PASSES = [5, 2.2];

const BLUR_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;
const BLUR_FRAGMENT = /* glsl */ `
  uniform sampler2D map;
  uniform vec2 direction;
  varying vec2 vUv;
  void main() {
    float sum = 0.0;
    float total = 0.0;
    for (int i = -6; i <= 6; i++) {
      float weight = exp(-float(i * i) / 14.0);
      sum += texture2D(map, vUv + direction * float(i)).a * weight;
      total += weight;
    }
    gl_FragColor = vec4(0.0, 0.0, 0.0, sum / total);
  }
`;

/**
 * Soft shadow where the model meets the ground: the model is seen from below, darker where it is
 * closer to the floor, then blurred onto a plane.
 */
export class ContactShadow {
  readonly scene = new Scene();
  private readonly target = new WebGLRenderTarget(TEXTURE_SIZE, TEXTURE_SIZE);
  private readonly scratch = new WebGLRenderTarget(TEXTURE_SIZE, TEXTURE_SIZE);
  private readonly camera = new OrthographicCamera();
  private readonly depth = new MeshDepthMaterial({ side: DoubleSide });
  private readonly blur = new ShaderMaterial({
    vertexShader: BLUR_VERTEX,
    fragmentShader: BLUR_FRAGMENT,
    uniforms: { map: { value: null }, direction: { value: [0, 0] } },
    depthTest: false,
    depthWrite: false,
  });
  private readonly quad = new Mesh(new PlaneGeometry(2, 2), this.blur);
  private readonly quadScene = new Scene();
  private readonly plane: Mesh<PlaneGeometry, MeshBasicMaterial>;

  constructor(bounds: Box3) {
    const width = bounds.max.x - bounds.min.x;
    const depth = bounds.max.z - bounds.min.z;
    const height = bounds.max.y - bounds.min.y;
    const side = Math.max(width, depth) * 1.25 + Math.max(width, depth, height) * 0.35;
    const x = (bounds.min.x + bounds.max.x) / 2;
    const z = (bounds.min.z + bounds.max.z) / 2;

    this.depth.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        /\}\s*$/,
        'gl_FragColor = vec4(0.0, 0.0, 0.0, pow(1.0 - gl_FragCoord.z, 2.0));\n}',
      );
    };
    this.camera.left = -side / 2;
    this.camera.right = side / 2;
    this.camera.top = side / 2;
    this.camera.bottom = -side / 2;
    this.camera.near = 0;
    this.camera.far = Math.max(side * 0.4, 1e-6);
    // Slightly below the floor, so that a flat base is not clipped.
    this.camera.position.set(x, bounds.min.y - side * 0.002, z);
    this.camera.rotation.x = Math.PI / 2;
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();

    this.quad.frustumCulled = false;
    this.quadScene.add(this.quad);

    const geometry = new PlaneGeometry(side, side).rotateX(Math.PI / 2);
    this.plane = new Mesh(
      geometry,
      new MeshBasicMaterial({
        map: this.target.texture,
        transparent: true,
        opacity: 0.45,
        depthWrite: false,
        toneMapped: false,
      }),
    );
    // Seen from below by the camera, so the texture is mirrored back; this also turns it face up.
    this.plane.scale.y = -1;
    this.plane.position.set(x, bounds.min.y - side * 0.002, z);
    this.scene.add(this.plane);
  }

  render(renderer: WebGLRenderer, scene: Scene): void {
    const { environment } = scene;
    scene.environment = null;
    scene.overrideMaterial = this.depth;
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(scene, this.camera);
    scene.overrideMaterial = null;
    scene.environment = environment;
    for (const radius of BLUR_PASSES) {
      this.pass(renderer, this.target, this.scratch, [radius / TEXTURE_SIZE, 0]);
      this.pass(renderer, this.scratch, this.target, [0, radius / TEXTURE_SIZE]);
    }
    renderer.setRenderTarget(null);
  }

  dispose(): void {
    this.target.dispose();
    this.scratch.dispose();
    this.depth.dispose();
    this.blur.dispose();
    this.quad.geometry.dispose();
    this.plane.geometry.dispose();
    this.plane.material.dispose();
  }

  private pass(
    renderer: WebGLRenderer,
    from: WebGLRenderTarget,
    to: WebGLRenderTarget,
    direction: [number, number],
  ): void {
    this.blur.uniforms.map!.value = from.texture;
    this.blur.uniforms.direction!.value = direction;
    renderer.setRenderTarget(to);
    renderer.clear();
    renderer.render(this.quadScene, this.camera);
  }
}
