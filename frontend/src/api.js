const TOKEN_KEY = 'repo-assist-token';

/** fetch with the API token, asking for it once if the server requires one (REPO_ASSIST_API_TOKEN). */
async function apiFetch(path, options = {}) {
  const send = () => {
    const token = sessionStorage.getItem(TOKEN_KEY);
    return fetch(path, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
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

export const listRepos = () => request('/api/repos');

export const checkFreshness = (repoId) => request(`/api/repos/${encodeURIComponent(repoId)}/freshness`);

export const ingestRepo = (url, ref) =>
  request('/api/repos', { method: 'POST', body: JSON.stringify({ url, ref: ref || null }) });

/**
 * Ask a question and receive server-sent events as they happen:
 * tool_call, tool_result, answer, error, done.
 */
export async function askStream(repoId, question, onEvent, signal) {
  const res = await apiFetch(`/api/repos/${encodeURIComponent(repoId)}/ask/stream`, {
    method: 'POST',
    body: JSON.stringify({ question }),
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
