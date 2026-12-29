const TOKEN_KEY = 'repo-assist-token';
const MODEL_KEY = 'repo-assist-model';

// The visitor's own provider key. sessionStorage: gone when the tab closes, never sent anywhere but with a question.
export const loadCredentials = () => JSON.parse(sessionStorage.getItem(MODEL_KEY) ?? 'null');
export const saveCredentials = (c) => sessionStorage.setItem(MODEL_KEY, JSON.stringify(c));
export const clearCredentials = () => sessionStorage.removeItem(MODEL_KEY);

function modelHeaders() {
  const c = loadCredentials();
  if (!c) return {};
  return { 'X-Model-Provider': c.provider, 'X-Model-Key': c.key, ...(c.model ? { 'X-Model-Name': c.model } : {}) };
}

/** fetch with the API token, asking for it once if the server requires one (REPO_ASSIST_API_TOKEN). */
async function apiFetch(path, options = {}) {
  const send = () => {
    const token = sessionStorage.getItem(TOKEN_KEY);
    return fetch(path, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}), ...options.headers },
    });
  };
  const res = await send();
  if (res.status !== 401) return res;
  const token = window.prompt('This server needs an API token:');
  if (!token) return res;
  sessionStorage.setItem(TOKEN_KEY, token.trim());
  return send();
}

async function request(path, options = {}) {
  const res = await apiFetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return res.json();
}

export const getConfig = () => request('/api/config');

export const getExamples = (repoId) => request(`/api/repos/${encodeURIComponent(repoId)}/examples`);

export const searchEvidence = (repoId, question) =>
  request(`/api/repos/${encodeURIComponent(repoId)}/search`, { method: 'POST', body: JSON.stringify({ question }) });

export const listRepos = () => request('/api/repos');

export const checkFreshness = (repoId) => request(`/api/repos/${encodeURIComponent(repoId)}/freshness`);

const REMOVE_KEY = 'repo-assist-added';

/** Secrets that let this browser remove the repositories it added to a public demo, by repository id. */
export const removeTokens = () => JSON.parse(localStorage.getItem(REMOVE_KEY) ?? '{}');

export async function ingestRepo(url, ref) {
  const repo = await request('/api/repos', { method: 'POST', body: JSON.stringify({ url, ref: ref || null }) });
  if (repo.remove_token) {
    localStorage.setItem(REMOVE_KEY, JSON.stringify({ ...removeTokens(), [repo.id]: repo.remove_token }));
  }
  return repo;
}

export async function removeRepo(repoId) {
  const { [repoId]: token, ...others } = removeTokens();
  const res = await apiFetch(`/api/repos/${encodeURIComponent(repoId)}`, {
    method: 'DELETE',
    headers: token ? { 'X-Remove-Token': token } : {},
  });
  if (!res.ok && res.status !== 404) throw new Error((await res.json()).detail);
  localStorage.setItem(REMOVE_KEY, JSON.stringify(others));
}

/**
 * Ask a question and receive server-sent events as they happen:
 * tool_call, tool_result, answer, error, done.
 */
export async function askStream(repoId, question, mode, onEvent, signal) {
  const res = await apiFetch(`/api/repos/${encodeURIComponent(repoId)}/ask/stream`, {
    method: 'POST',
    headers: modelHeaders(),
    body: JSON.stringify({ question, mode }),
    signal,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of frame.split('\n')) {
        if (line.startsWith('data: ')) onEvent(JSON.parse(line.slice(6)));
      }
    }
  }
}
