import { describe, expect, it } from 'vitest';
import { assetMap, makeAsset, makeModel } from '../testing/fixtures.js';
import { createDraft, resolveInputs } from './drafts.js';
import {
  acceptsAsset,
  acceptsFile,
  countNoun,
  formatList,
  missingReason,
  requirementText,
  toggleInput,
} from './inputs.js';

const image = makeModel();
const glb = makeModel({ inputMimeTypes: ['model/gltf-binary'] });
const free = makeModel({ minInputs: 0, maxInputs: 0, inputMimeTypes: [] });
const pair = makeModel({ minInputs: 1, maxInputs: 2 });
const voice = makeModel({
  studio: 'voice',
  minInputs: 0,
  maxInputs: 1,
  inputMimeTypes: ['audio/wav', 'audio/mpeg'],
  params: [
    {
      name: 'text',
      type: 'text',
      label: 'Texte',
      description: '',
      default: '',
      maxLength: 100,
      control: 'multiline',
    },
  ],
});

describe('accepted files', () => {
  it('checks the type, and the extension when the system gives none', () => {
    expect(acceptsFile(image, { name: 'a.png', type: 'image/png' })).toBe(true);
    expect(acceptsFile(image, { name: 'a.svg', type: 'image/svg+xml' })).toBe(false);
    expect(acceptsFile(glb, { name: 'Coffre.GLB', type: '' })).toBe(true);
    expect(acceptsFile(glb, { name: 'a.obj', type: '' })).toBe(false);
  });
  it('takes outputs of other models, never for a model without input', () => {
    const output = makeAsset({ kind: 'output' });
    expect(acceptsAsset(image, output)).toBe(true);
    expect(acceptsAsset(glb, output)).toBe(false);
    expect(acceptsAsset(free, output)).toBe(false);
  });
  it('names formats and quantities in French', () => {
    expect(formatList(image)).toBe('PNG, JPG');
    expect(countNoun(image, 1)).toBe('une image');
    expect(countNoun(voice, 2)).toBe('2 fichiers audio');
    expect(requirementText(voice)).toBe('Facultatif');
    expect(requirementText(pair)).toBe('De 1 à 2');
  });
});

describe('selection', () => {
  it('replaces the last slot when the model is full', () => {
    expect(toggleInput(image, ['a'], 'b')).toEqual(['b']);
    expect(toggleInput(pair, ['a', 'b'], 'c')).toEqual(['a', 'c']);
    expect(toggleInput(pair, ['a', 'b'], 'a')).toEqual(['b']);
  });
  it('offers the last source to a model that needs one, unless the user chose otherwise', () => {
    const assets = assetMap(makeAsset(), makeAsset({ id: 'w', mimeType: 'audio/wav' }));
    const draft = createDraft(image);
    expect(resolveInputs(image, draft, ['a1'], assets)).toEqual(['a1']);
    expect(resolveInputs(image, draft, ['w'], assets)).toEqual([]);
    expect(resolveInputs(image, { ...draft, inputIds: [] }, ['a1'], assets)).toEqual([]);
    expect(resolveInputs(voice, createDraft(voice), ['w'], assets)).toEqual([]);
  });
});

describe('missingReason', () => {
  it('blocks only what the model really needs', () => {
    expect(missingReason(image, {}, [])).toContain('une image');
    expect(missingReason(image, {}, ['a'])).toBeNull();
    expect(missingReason(free, {}, [])).toBeNull();
    expect(missingReason(voice, { text: '  ' }, [])).toContain('texte');
    expect(missingReason(voice, { text: 'Bonjour' }, [])).toBeNull();
  });
});
