import type { ReactNode } from 'react';

import { BACKGROUND_LABELS, type Background } from './backgrounds';
import { Icon, type IconName } from './icons';

interface ToolButtonProps {
  icon: IconName;
  label: string;
  onClick: () => void;
  /** Set for toggles only. */
  pressed?: boolean;
  disabled?: boolean;
  /** Visible text next to the icon. */
  text?: string;
}

export function ToolButton({ icon, label, onClick, pressed, disabled, text }: ToolButtonProps) {
  return (
    <button
      type="button"
      className="fv-btn"
      aria-label={label}
      title={label}
      aria-pressed={pressed}
      disabled={disabled}
      onClick={onClick}
    >
      <Icon name={icon} />
      {text && <span className="fv-btn-text">{text}</span>}
    </button>
  );
}

interface SegmentedProps<T extends string> {
  label: string;
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (value: T) => void;
}

export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: SegmentedProps<T>) {
  return (
    <div className="fv-segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          className="fv-segment"
          aria-pressed={option.value === value}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

interface BackgroundPickerProps {
  value: Background;
  options: readonly Background[];
  onChange: (value: Background) => void;
}

export function BackgroundPicker({ value, options, onChange }: BackgroundPickerProps) {
  return (
    <div className="fv-swatches" role="group" aria-label="Fond">
      {options.map((option) => (
        <button
          key={option}
          type="button"
          className={`fv-swatch fv-swatch-${option}`}
          aria-label={`Fond ${BACKGROUND_LABELS[option].toLowerCase()}`}
          title={`Fond ${BACKGROUND_LABELS[option].toLowerCase()}`}
          aria-pressed={option === value}
          onClick={() => onChange(option)}
        />
      ))}
    </div>
  );
}

export function Loading({ children }: { children: ReactNode }) {
  return (
    <div className="fv-state" role="status">
      <span className="fv-spinner" aria-hidden="true" />
      <p>{children}</p>
    </div>
  );
}

export function Failure({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="fv-state" role="alert">
      <Icon name="warning" size={28} />
      <p>{message}</p>
      {onRetry && <ToolButton icon="retry" label="Réessayer" text="Réessayer" onClick={onRetry} />}
    </div>
  );
}
