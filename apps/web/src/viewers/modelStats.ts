import {
  Box3,
  Mesh,
  Texture,
  Vector3,
  type AnimationClip,
  type AnimationMixer,
  type InstancedMesh,
  type Material,
  type Object3D,
} from 'three';

export interface ModelStats {
  triangles: number;
  vertices: number;
  materials: number;
  /** Side of the largest texture, 0 without texture. */
  textureSize: number;
  size: [number, number, number];
}

export function materialsOf(mesh: Mesh): Material[] {
  return Array.isArray(mesh.material) ? mesh.material : [mesh.material];
}

export function texturesOf(material: Material): Texture[] {
  return Object.values(material).filter((value): value is Texture => value instanceof Texture);
}

export function measureModel(root: Object3D, bounds: Box3): ModelStats {
  let triangles = 0;
  let vertices = 0;
  let textureSize = 0;
  const materials = new Set<Material>();
  root.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    const mesh = object as Mesh;
    const copies = (mesh as Partial<InstancedMesh>).count ?? 1;
    const count = mesh.geometry.getAttribute('position')?.count ?? 0;
    vertices += count * copies;
    triangles += Math.floor((mesh.geometry.index?.count ?? count) / 3) * copies;
    for (const material of materialsOf(mesh)) {
      materials.add(material);
      for (const texture of texturesOf(material)) {
        const image = texture.image as { width?: number; height?: number } | null;
        textureSize = Math.max(textureSize, image?.width ?? 0, image?.height ?? 0);
      }
    }
  });
  const size = bounds.getSize(new Vector3());
  return {
    triangles,
    vertices,
    materials: materials.size,
    textureSize,
    size: [size.x, size.y, size.z],
  };
}

/** Bounds at rest; skinned and morphed meshes are measured vertex by vertex. */
export function boundsOf(root: Object3D): Box3 {
  root.updateMatrixWorld(true);
  const bounds = new Box3().setFromObject(root, true);
  return bounds.isEmpty() ? new Box3(new Vector3(-0.5, 0, -0.5), new Vector3(0.5, 1, 0.5)) : bounds;
}

const POSES_PER_CLIP = 6;
const MAX_POSED_VERTICES = 60_000;

/** Union of the model at rest and of poses sampled in its clips. */
export function animatedBounds(
  root: Object3D,
  mixer: AnimationMixer,
  clips: readonly AnimationClip[],
  rest: Box3,
): Box3 {
  let vertices = 0;
  root.traverse((object) => {
    if (object instanceof Mesh) vertices += object.geometry.getAttribute('position')?.count ?? 0;
  });
  if (vertices > MAX_POSED_VERTICES) return rest;
  const reach = rest.clone();
  for (const clip of clips.slice(0, 8)) {
    const action = mixer.clipAction(clip).play();
    for (let pose = 0; pose < POSES_PER_CLIP; pose += 1) {
      action.time = (clip.duration * pose) / POSES_PER_CLIP;
      mixer.update(0);
      reach.union(boundsOf(root));
    }
    action.stop();
  }
  root.updateMatrixWorld(true);
  const side = (box: Box3) => box.getSize(new Vector3()).length();
  // A model that travels away would become a dot: keep the framing at rest instead.
  return side(reach) > side(rest) * 2.5 ? rest : reach;
}

/**
 * Distance at which a camera looking from `direction` frames the box at any turn around the
 * vertical axis, so that auto-rotation never cuts the model.
 */
export function framingDistance(
  size: Vector3,
  direction: Vector3,
  fovDegrees: number,
  aspect: number,
): number {
  const tanY = Math.tan((fovDegrees * Math.PI) / 360);
  const tanX = tanY * aspect;
  const forward = direction.clone().normalize();
  const right = new Vector3(0, 1, 0).cross(forward).normalize();
  const up = forward.clone().cross(right);
  const radius = Math.hypot(size.x, size.z) / 2;
  const corner = new Vector3();
  let distance = 0;
  for (let step = 0; step < 24; step += 1) {
    const angle = (step / 24) * Math.PI * 2;
    for (const y of [-size.y / 2, size.y / 2]) {
      corner.set(Math.cos(angle) * radius, y, Math.sin(angle) * radius);
      const depth = corner.dot(forward);
      distance = Math.max(
        distance,
        depth + Math.abs(corner.dot(right)) / tanX,
        depth + Math.abs(corner.dot(up)) / tanY,
      );
    }
  }
  return distance;
}
