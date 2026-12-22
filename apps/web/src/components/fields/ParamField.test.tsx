// @vitest-environment jsdom
import type { ModelParamDto } from '@forge/shared';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ParamValue } from '../../lib/params.js';
import { makeModel } from '../../testing/fixtures.js';
import { ParamField } from './ParamField.js';

afterEach(cleanup);

const param = (name: string) => makeModel().params.find((p) => p.name === name) as ModelParamDto;

function show(p: ModelParamDto, value: ParamValue = p.default) {
  const onChange = vi.fn();
  render(
    <ParamField
      param={p}
      id="f"
      value={value}
      seedLocked={false}
      onChange={onChange}
      onSeedLock={vi.fn()}
    />,
  );
  return onChange;
}

describe('ParamField', () => {
  it('commits a typed number once, within the bounds', () => {
    const onChange = show(param('size'));
    const entry = screen.getByRole('textbox');
    fireEvent.change(entry, { target: { value: '9999' } });
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.keyDown(entry, { key: 'Enter' });
    expect(onChange).toHaveBeenCalledWith(256);
  });

  it('gives back the current value when the typed one is not a number', () => {
    const onChange = show(param('size'));
    const entry = screen.getByRole<HTMLInputElement>('textbox');
    fireEvent.change(entry, { target: { value: 'abc' } });
    fireEvent.blur(entry);
    expect(entry.value).toBe('64');
    expect(onChange).not.toHaveBeenCalled();
  });

  it('shows few options side by side and many as a list, with their labels', () => {
    const onChange = show(param('palette'));
    fireEvent.click(screen.getByRole('radio', { name: 'Console portable' }));
    expect(onChange).toHaveBeenCalledWith('gb');
    cleanup();
    const options = ['a', 'b', 'c', 'd', 'e'];
    show({ ...param('palette'), options, optionLabels: options.map((o) => `Choix ${o}`) }, 'a');
    expect(screen.getByRole('combobox', { name: 'Palette' })).toBeTruthy();
    expect(screen.getByRole('option', { name: 'Choix e' })).toBeTruthy();
  });

  it('counts the characters of a text', () => {
    show(param('title'), 'Héros');
    expect(screen.getByText('5/40')).toBeTruthy();
  });

  it('opens the explanation on demand', () => {
    show(param('size'));
    const help = screen.getByRole('button', { name: 'Aide : Taille' });
    fireEvent.click(help);
    expect(help.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByText('Côté du sprite.').className).toBe('field-help');
  });
});
