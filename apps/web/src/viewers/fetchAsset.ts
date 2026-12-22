export class AssetError extends Error {}

/** Raised when the body is larger than what the caller can hold in memory. */
export class AssetTooLargeError extends Error {}

function messageForStatus(status: number): string {
  if (status === 401 || status === 403) return 'Vous n’avez pas accès à ce fichier.';
  if (status === 404 || status === 410) return 'Ce fichier n’existe plus.';
  return `Le serveur a répondu avec une erreur (${status}).`;
}

export async function fetchAsset(
  url: string,
  signal: AbortSignal,
  maxBytes = Infinity,
): Promise<ArrayBuffer> {
  let response: Response;
  try {
    response = await fetch(url, { credentials: 'same-origin', signal });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new AssetError('Le fichier n’a pas pu être chargé. Vérifiez votre connexion.');
  }
  if (!response.ok) throw new AssetError(messageForStatus(response.status));
  if (Number(response.headers.get('content-length')) > maxBytes) {
    void response.body?.cancel();
    throw new AssetTooLargeError();
  }
  const data = await response.arrayBuffer();
  if (data.byteLength > maxBytes) throw new AssetTooLargeError();
  return data;
}

export function describeError(error: unknown, fallback: string): string {
  return error instanceof AssetError ? error.message : fallback;
}
