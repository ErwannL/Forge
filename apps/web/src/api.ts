import type {
  ApiErrorBody,
  AssetDto,
  JobDto,
  ModelDto,
  Page,
  ProjectDto,
  UsageDto,
  UserDto,
} from '@forge/shared';

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

/**
 * Thin client over the Forge API. Authentication relies on the httpOnly session cookie;
 * no secret is ever held in JavaScript. The custom header satisfies the API's CSRF check.
 */
async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  headers: Record<string, string> = {},
): Promise<T> {
  const init: RequestInit = {
    method,
    credentials: 'same-origin',
    headers: { 'x-forge-client': 'web', ...headers },
  };
  if (body instanceof FormData) {
    init.body = body;
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)['content-type'] = 'application/json';
  }
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, 'network', 'Impossible de joindre le serveur Forge.');
  }
  if (res.status === 204) return undefined as T;
  const data: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const err = (data as ApiErrorBody | null)?.error;
    throw new ApiError(res.status, err?.code ?? 'unknown', err?.message ?? `Erreur ${res.status}`);
  }
  if (data === null) {
    // A non-JSON success usually means a proxy served something other than the API.
    throw new ApiError(
      res.status,
      'invalid_response',
      'Réponse inattendue du serveur (API injoignable ?).',
    );
  }
  return data as T;
}

export interface JobRequest {
  projectId: string;
  modelId: string;
  params: Record<string, unknown>;
  inputAssetIds: string[];
}

const after = (cursor?: string) => (cursor ? `&cursor=${encodeURIComponent(cursor)}` : '');

export const api = {
  me: () => request<UserDto>('GET', '/v1/auth/me'),
  login: (email: string, password: string) =>
    request<void>('POST', '/v1/auth/login', { email, password }),
  register: (email: string, password: string) =>
    request<UserDto>('POST', '/v1/auth/register', { email, password }),
  logout: () => request<void>('POST', '/v1/auth/logout'),
  listProjects: () => request<Page<ProjectDto>>('GET', '/v1/projects?limit=100'),
  createProject: (name: string, description: string | null) =>
    request<ProjectDto>('POST', '/v1/projects', { name, description }),
  getProject: (id: string) => request<ProjectDto>('GET', `/v1/projects/${id}`),
  listAssets: (projectId: string, cursor?: string) =>
    request<Page<AssetDto>>('GET', `/v1/projects/${projectId}/assets?limit=100${after(cursor)}`),
  latestOutputs: (projectId: string, limit: number) =>
    request<Page<AssetDto>>('GET', `/v1/projects/${projectId}/assets?kind=output&limit=${limit}`),
  getAsset: (id: string) => request<AssetDto>('GET', `/v1/assets/${id}`),
  uploadAsset: (projectId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<AssetDto>('POST', `/v1/projects/${projectId}/assets`, form);
  },
  listJobs: (projectId: string, cursor?: string) =>
    request<Page<JobDto>>('GET', `/v1/projects/${projectId}/jobs?limit=50${after(cursor)}`),
  createJob: (input: JobRequest, idempotencyKey: string) =>
    request<JobDto>('POST', '/v1/jobs', input, { 'idempotency-key': idempotencyKey }),
  cancelJob: (id: string) => request<JobDto>('POST', `/v1/jobs/${id}/cancel`),
  listModels: () => request<{ items: ModelDto[] }>('GET', '/v1/models'),
  usage: () => request<UsageDto>('GET', '/v1/usage'),
};

export const assetUrl = (id: string, download = false) =>
  `/v1/assets/${id}/content${download ? '?download=1' : ''}`;
