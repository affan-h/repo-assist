import { useCallback, useEffect, useRef, useState } from 'react';
import {
  askStream,
  checkFreshness,
  getConfig,
  getExamples,
  ingestRepo,
  listRepos,
  removeRepo,
  loadCredentials,
  searchEvidence,
} from './api.js';
import Sidebar from './components/Sidebar.jsx';
import Turn from './components/Turn.jsx';

const SAMPLE_QUESTIONS = {
  httpx: [
    'What does Client._transport_for_url return when no mount pattern matches?',
    'Trace the call chain from Client.get() to the point where httpcore is called.',
    'Why was sync support dropped in httpx 0.8?',
    'Why did the authors choose 5 seconds as the default timeout?',
  ],
  got: [
    'How does got decide how long to wait before retrying a request?',
    'Where does got merge hooks when got.extend() is called?',
    'Why did got v10 change the json option?',
    'What hooks does got expose and when does each run?',
  ],
  default: [
    'What are the main entry points of this library?',
    'Where is configuration loaded and validated?',
    'Why was the most recent major version released?',
  ],
};

// Scores: 39 held-out questions with Claude Sonnet 5.6, see the README.
const MODES = [
  { id: 'agent', label: 'Agent', note: 'Investigates step by step with tools. 76% in our test.' },
  { id: 'rag_fusion', label: 'RAG-Fusion', note: 'Several searches merged by rank, then one answer. 89% in our test.' },
];

export default function App() {
  const [repos, setRepos] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [turnsByRepo, setTurnsByRepo] = useState({});
  const [question, setQuestion] = useState('');
  const [loadError, setLoadError] = useState(null);
  const [freshness, setFreshness] = useState(null);
  const [config, setConfig] = useState(null);
  const [credentials, setCredentials] = useState(loadCredentials);
  const [examples, setExamples] = useState([]);
  const [mode, setMode] = useState('agent');
  const [openWhenReady, setOpenWhenReady] = useState(null);
  const bottomRef = useRef(null);

  const refresh = useCallback(async () => {
    try {
      const data = await listRepos();
      setRepos(data);
      setLoadError(null);
      setSelectedId((current) => current ?? data.find((r) => Object.keys(r.stats).length)?.id ?? null);
    } catch (err) {
      setLoadError(`Cannot reach the API: ${err.message}`);
    }
  }, []);

  useEffect(() => {
    refresh();
    getConfig()
      .then(setConfig)
      .catch(() => {});
  }, [refresh]);

  // Poll while any repository is being indexed.
  const indexing = repos.some((r) => r.status === 'queued' || r.status === 'ingesting');
  useEffect(() => {
    if (!indexing) return undefined;
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [indexing, refresh]);

  // Open a repository someone just added, once it can be used.
  useEffect(() => {
    if (openWhenReady && repos.some((r) => r.id === openWhenReady && r.status === 'ready')) {
      setSelectedId(openWhenReady);
      setOpenWhenReady(null);
    }
  }, [repos, openWhenReady]);

  const repo = repos.find((r) => r.id === selectedId);
  const turns = turnsByRepo[selectedId] ?? [];

  // Is the index behind GitHub? Best effort: offline just means no notice.
  const indexedSha = repo?.commit_sha;
  useEffect(() => {
    setFreshness(null);
    setExamples([]);
    if (!selectedId || !indexedSha || !config) return undefined;
    let current = true;
    getExamples(selectedId)
      .then((e) => current && setExamples(e))
      .catch(() => {});
    if (!config.public) {
      checkFreshness(selectedId)
        .then((f) => current && setFreshness(f))
        .catch(() => {});
    }
    return () => {
      current = false;
    };
  }, [selectedId, indexedSha, config]);
  const busy = turns.some((t) => t.status === 'running');

  useEffect(() => {
    // To the start of the newest answer, which may be longer than the screen.
    bottomRef.current?.previousElementSibling?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [turns.length]);

  function updateTurn(repoId, turnId, update) {
    setTurnsByRepo((all) => ({
      ...all,
      [repoId]: (all[repoId] ?? []).map((t) => (t.id === turnId ? update(t) : t)),
    }));
  }

  const savedAnswers = examples.filter((e) => e.mode === mode);
  // On the public demo the server has no model of its own: a question needs the visitor's key.
  const canAsk = !config?.public || Boolean(credentials);

  function addTurn(repoId, turn) {
    const id = crypto.randomUUID();
    setTurnsByRepo((all) => ({ ...all, [repoId]: [...(all[repoId] ?? []), { id, steps: [], ...turn }] }));
    return id;
  }

  function showExample(example) {
    addTurn(repo.id, { question: example.question, status: 'done', saved: true });
  }

  /** A saved question shows the answer of the mode that is selected now, so switching compares them. */
  function savedTurn(turn) {
    const example = savedAnswers.find((e) => e.question === turn.question);
    if (!example) return turn;
    const steps = example.trace.map((t, i) => ({ ...t, id: i, done: true }));
    return { ...turn, mode, steps, result: example };
  }

  async function search(text) {
    const q = text.trim();
    if (q.length < 3 || !repo || busy) return;
    const repoId = repo.id;
    const turnId = addTurn(repoId, { question: q, status: 'running', searching: true });
    setQuestion('');
    try {
      const { citations } = await searchEvidence(repoId, q);
      updateTurn(repoId, turnId, (t) => ({ ...t, status: 'done', evidence: citations }));
    } catch (err) {
      updateTurn(repoId, turnId, (t) => ({ ...t, status: 'error', error: err.message }));
    }
  }

  async function ask(text) {
    if (!canAsk) {
      search(text);
      return;
    }
    const q = text.trim();
    if (!q || !repo || busy) return;
    const repoId = repo.id;
    setQuestion('');
    const turnId = addTurn(repoId, { question: q, status: 'running', mode });

    const onEvent = (event) => {
      if (event.type === 'tool_call') {
        updateTurn(repoId, turnId, (t) => ({ ...t, steps: [...t.steps, { ...event, done: false }] }));
      } else if (event.type === 'tool_result') {
        updateTurn(repoId, turnId, (t) => ({
          ...t,
          steps: t.steps.map((s) => (s.id === event.id ? { ...s, done: true, summary: event.summary } : s)),
        }));
      } else if (event.type === 'answer') {
        updateTurn(repoId, turnId, (t) => ({ ...t, status: 'done', result: event.result }));
      } else if (event.type === 'error') {
        updateTurn(repoId, turnId, (t) => ({ ...t, status: 'error', error: event.message }));
      }
    };

    try {
      await askStream(repoId, q, mode, onEvent);
    } catch (err) {
      updateTurn(repoId, turnId, (t) => ({ ...t, status: 'error', error: err.message }));
    }
  }

  async function handleIngest(url, ref) {
    const created = await ingestRepo(url, ref);
    setOpenWhenReady(created.id);
    await refresh();
    return created;
  }

  async function handleRemove(repoId) {
    await removeRepo(repoId);
    setTurnsByRepo(({ [repoId]: _, ...others }) => others);
    if (repoId === selectedId) setSelectedId(null); // refresh picks another
    await refresh();
  }

  const samples = SAMPLE_QUESTIONS[repo?.name] ?? SAMPLE_QUESTIONS.default;

  return (
    <div className="layout">
      <Sidebar
        repos={repos}
        selectedId={selectedId}
        onSelect={setSelectedId}
        onIngest={handleIngest}
        onRemove={handleRemove}
        config={config}
        credentials={credentials}
        onCredentials={setCredentials}
      />

      <main className="main">
        {loadError && <div className="banner error-text">{loadError}</div>}

        {!repo ? (
          <div className="empty">
            <h1>Ask grounded questions about a codebase</h1>
            <p className="muted">
              Index a GitHub repository, then ask what the code does, where something lives, how it works, or why it
              was designed that way. Every answer cites the exact lines, commits, issues or PRs it is based on.
            </p>
          </div>
        ) : (
          <>
            <header className="main-header">
              <div>
                <h1>
                  {repo.owner}/{repo.name}
                </h1>
                <a
                  className="muted small"
                  href={`${repo.url}/tree/${repo.commit_sha}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  indexed at {repo.commit_sha?.slice(0, 10)}
                </a>
                {freshness?.stale && (
                  <span className="small warn-text">
                    {' '}
                    · GitHub has newer commits{' '}
                    <button
                      className="link-button"
                      disabled={indexing}
                      onClick={() => handleIngest(repo.url, repo.requested_ref).catch((e) => setLoadError(e.message))}
                    >
                      {indexing ? 'Updating…' : 'Update index'}
                    </button>
                  </span>
                )}
              </div>
              {turns.length > 0 && !busy && (
                <button
                  className="link-button small"
                  onClick={() => setTurnsByRepo((all) => ({ ...all, [repo.id]: [] }))}
                >
                  ← Back to the questions
                </button>
              )}
            </header>

            {config && (
              <fieldset className="modes">
                <legend className="muted small">
                  How to answer{canAsk ? '' : ' (saved answers are free; new questions need your AI key)'}
                </legend>
                {MODES.map((m) => (
                  <label key={m.id} className={`mode ${mode === m.id ? 'selected' : ''}`}>
                    <input type="radio" name="mode" value={m.id} checked={mode === m.id} onChange={() => setMode(m.id)} />
                    <span>
                      <strong>{m.label}</strong> <span className="muted small">{m.note}</span>
                    </span>
                  </label>
                ))}
              </fieldset>
            )}

            <section className="conversation">
              {turns.length === 0 && (
                <div className="samples">
                  {savedAnswers.length > 0 && (
                    <>
                      <p className="muted">Saved answers by {MODES.find((m) => m.id === mode).label}, free to open. Switch the mode above to compare.</p>
                      {savedAnswers.map((e) => (
                        <button key={e.id} className="sample" onClick={() => showExample(e)}>
                          {e.question}
                        </button>
                      ))}
                    </>
                  )}
                  <p className="muted">
                    {canAsk
                      ? 'Try one of these, or ask your own. Each question is answered independently.'
                      : 'You can also search the evidence below for free. To get written answers to your own questions, add your own AI key in the side panel.'}
                  </p>
                  {canAsk && samples.map((s) => (
                    <button key={s} className="sample" onClick={() => ask(s)}>
                      {s}
                    </button>
                  ))}
                </div>
              )}
              {turns.map((t) => (
                <Turn key={t.saved ? `${t.id}-${mode}` : t.id} turn={t.saved ? savedTurn(t) : t} />
              ))}
              <div ref={bottomRef} />
            </section>

            <form
              className="composer"
              onSubmit={(e) => {
                e.preventDefault();
                ask(question);
              }}
            >
              <textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    ask(question);
                  }
                }}
                placeholder={canAsk ? `Ask about ${repo.name}… (Enter to send)` : `Search ${repo.name}'s code and history… (free, no key)`}
                rows={2}
                aria-label="Question"
              />
              {canAsk && (
                <button
                  type="button"
                  className="secondary"
                  title="Show matching code and history without using an AI model"
                  disabled={busy || question.trim().length < 3}
                  onClick={() => search(question)}
                >
                  Search only
                </button>
              )}
              <button type="submit" disabled={busy || question.trim().length < 3}>
                {busy ? 'Working…' : canAsk ? 'Ask' : 'Search'}
              </button>
            </form>
          </>
        )}
      </main>
    </div>
  );
}
