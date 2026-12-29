import { useState } from 'react';
import { clearCredentials, saveCredentials } from '../api.js';

/** Lets visitors use their own model account. The key stays in this browser tab. */
export default function ModelPanel({ config, credentials, onChange }) {
  const [provider, setProvider] = useState(credentials?.provider ?? 'anthropic');
  const [key, setKey] = useState('');
  const [model, setModel] = useState(credentials?.model ?? '');
  const info = config.providers[provider];

  if (credentials) {
    return (
      <section className="model-panel">
        <h2 className="section-label">Your model</h2>
        <p className="small">
          {config.providers[credentials.provider]?.label} ·{' '}
          <code>{credentials.model || config.providers[credentials.provider]?.default_model}</code>
        </p>
        <button
          className="link-button small"
          onClick={() => {
            clearCredentials();
            onChange(null);
          }}
        >
          Remove key
        </button>
      </section>
    );
  }

  return (
    <form
      className="ingest-form model-panel"
      onSubmit={(e) => {
        e.preventDefault();
        const saved = { provider, key: key.trim(), model: model.trim() };
        saveCredentials(saved);
        setKey('');
        onChange(saved);
      }}
    >
      <h2 className="section-label">{config.public ? 'Use your own AI key' : 'Use another AI key (optional)'}</h2>
      <select value={provider} onChange={(e) => setProvider(e.target.value)} aria-label="Provider">
        {Object.entries(config.providers).map(([id, p]) => (
          <option key={id} value={id}>
            {p.label}
          </option>
        ))}
      </select>
      <input
        type="password"
        value={key}
        onChange={(e) => setKey(e.target.value)}
        placeholder="API key"
        aria-label="API key"
        autoComplete="off"
        spellCheck={false}
        required
      />
      <input
        value={model}
        onChange={(e) => setModel(e.target.value)}
        placeholder={`${info.default_model} (default)`}
        aria-label="Model name"
        spellCheck={false}
      />
      <button type="submit" disabled={key.trim().length < 16}>
        Use this key
      </button>
      <p className="muted small">
        {info.note}{' '}
        <a href={info.key_url} target="_blank" rel="noreferrer">
          Get a key ↗
        </a>
      </p>
      <p className="muted small">
        Your key stays in this browser tab until you close it. It is sent through this server to the provider with each
        question, and is never saved or logged.
      </p>
    </form>
  );
}
