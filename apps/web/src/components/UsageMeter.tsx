import type { UsageDto } from '@forge/shared';

/** Real figures from the API: daily quota and jobs in flight. */
export function UsageMeter({ usage }: { usage: UsageDto }) {
  return (
    <div className="usage">
      <meter
        min={0}
        max={Math.max(1, usage.unitsLimit)}
        value={usage.unitsUsed}
        aria-label="Quota du jour utilisé"
      />
      <span className="small">
        <b>
          {usage.unitsUsed}/{usage.unitsLimit}
        </b>{' '}
        <span className="muted">unités aujourd’hui</span>
      </span>
    </div>
  );
}
