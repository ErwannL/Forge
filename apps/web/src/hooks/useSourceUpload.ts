import type { AssetDto, ModelDto } from '@forge/shared';
import { useCallback, useState } from 'react';
import { describeError } from '../lib/errors.js';
import { acceptsFile, formatList, toggleInput } from '../lib/inputs.js';

interface Options {
  model: ModelDto;
  selected: string[];
  onChange: (ids: string[]) => void;
  upload: (file: File) => Promise<AssetDto>;
}

/** Imports files coming from a drop, a paste or the file dialog, then selects them. */
export function useSourceUpload({ model, selected, onChange, upload }: Options) {
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addFiles = useCallback(
    async (files: File[]) => {
      const accepted = files.filter((f) => acceptsFile(model, f)).slice(0, model.maxInputs);
      if (accepted.length === 0) {
        if (files.length > 0) setError(`Format refusé. Ce modèle accepte : ${formatList(model)}.`);
        return;
      }
      setUploading(true);
      setError(null);
      let ids = selected;
      try {
        for (const file of accepted) {
          const asset = await upload(file);
          ids = toggleInput(model, ids, asset.id);
          onChange(ids);
        }
      } catch (err) {
        setError(describeError(err));
      } finally {
        setUploading(false);
      }
    },
    [model, selected, onChange, upload],
  );

  return { addFiles, uploading, error };
}
