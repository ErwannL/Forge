import { type FormEvent, useState } from 'react';
import { api } from '../api.js';
import { Mark } from '../components/icons.js';
import { StudioStrip } from '../components/StudioStrip.js';
import { describeError } from '../lib/errors.js';

export function LoginPage({ onAuthenticated }: { onAuthenticated: () => Promise<void> }) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (mode === 'login') await api.login(email, password);
      else await api.register(email, password);
      await onAuthenticated();
    } catch (err) {
      setError(describeError(err));
    } finally {
      setBusy(false);
    }
  }

  const login = mode === 'login';
  return (
    <main className="auth">
      <section className="auth-pitch" aria-label="Présentation">
        <p className="brand large">
          <Mark />
          <span>Forge</span>
        </p>
        <h1>Tout ce qu’il faut à votre jeu, dans un seul atelier.</h1>
        <StudioStrip />
      </section>
      <form className="auth-form" onSubmit={submit} aria-labelledby="auth-title">
        <h2 id="auth-title">{login ? 'Connexion' : 'Créer un compte'}</h2>
        <label>
          Adresse e-mail
          <input
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </label>
        <label>
          Mot de passe
          <input
            type="password"
            autoComplete={login ? 'current-password' : 'new-password'}
            minLength={10}
            required
            aria-describedby={login ? undefined : 'password-rule'}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {!login && (
          <p className="muted small" id="password-rule">
            10 caractères au minimum.
          </p>
        )}
        {error && (
          <p role="alert" className="error small">
            {error}
          </p>
        )}
        <button type="submit" className="primary" disabled={busy}>
          {busy ? 'Un instant…' : login ? 'Se connecter' : 'Créer le compte'}
        </button>
        <button
          type="button"
          className="quiet"
          onClick={() => {
            setMode(login ? 'register' : 'login');
            setError(null);
          }}
        >
          {login ? 'Pas encore de compte ? S’inscrire' : 'Déjà un compte ? Se connecter'}
        </button>
      </form>
    </main>
  );
}
