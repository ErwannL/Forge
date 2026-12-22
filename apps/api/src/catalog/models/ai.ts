import { type CatalogModel, definePlanned } from '../define.js';

const triposr = definePlanned({
  id: 'stabilityai/triposr',
  name: 'TripoSR (image → 3D)',
  description: 'Reconstruction 3D mono-image. Nécessite un worker GPU — non intégré.',
  kind: 'ai',
  studio: 'model3d',
  task: 'image-to-3d',
  inputMimeTypes: ['image/png', 'image/jpeg'],
  outputMimeTypes: ['model/gltf-binary'],
  license: {
    code: 'MIT',
    weights: 'MIT (à re-vérifier avant intégration)',
    notes: 'Voir docs/models.md.',
  },
});

const sf3d = definePlanned({
  id: 'stabilityai/stable-fast-3d',
  name: 'Stable Fast 3D (image → 3D)',
  description: 'Mesh texturé UV depuis une image. Nécessite GPU — non intégré.',
  kind: 'ai',
  studio: 'model3d',
  task: 'image-to-3d',
  inputMimeTypes: ['image/png', 'image/jpeg'],
  outputMimeTypes: ['model/gltf-binary'],
  license: {
    code: 'Stability AI Community License',
    weights: 'Stability AI Community License (seuil de revenus pour usage commercial)',
    notes: 'Voir docs/models.md.',
  },
});

export const aiModels: readonly CatalogModel[] = [triposr, sf3d];
