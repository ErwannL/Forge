import type { UserDto } from '@forge/shared';
import { useCallback, useEffect, useState } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { api, ApiError } from './api.js';
import { describeError } from './lib/errors.js';
import { LoginPage } from './pages/LoginPage.js';
import { ProjectsPage } from './pages/ProjectsPage.js';
import { WorkspacePage } from './pages/WorkspacePage.js';
import { SessionContext } from './session.js';

type AuthState =
  | { status: 'loading' }
  | { status: 'anonymous' }
  | { status: 'error'; message: string }
  | { status: 'ready'; user: UserDto };

export function App() {
  const [auth, setAuth] = useState<AuthState>({ status: 'loading' });

  const refresh = useCallback(async () => {
    try {
      setAuth({ status: 'ready', user: await api.me() });
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setAuth({ status: 'anonymous' });
      else setAuth({ status: 'error', message: describeError(err) });
    }
  }, []);
  const logout = useCallback(async () => {
    await api.logout();
    setAuth({ status: 'anonymous' });
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  if (auth.status === 'loading')
    return (
      <p className="center muted" role="status">
        Chargement…
      </p>
    );
  if (auth.status === 'error') {
    return (
      <div className="center">
        <p role="alert" className="error">
          {auth.message}
        </p>
        <button type="button" className="secondary" onClick={() => void refresh()}>
          Réessayer
        </button>
      </div>
    );
  }
  if (auth.status === 'anonymous') return <LoginPage onAuthenticated={refresh} />;

  return (
    <SessionContext.Provider value={{ user: auth.user, logout }}>
      <Routes>
        <Route path="/" element={<ProjectsPage />} />
        <Route path="/projects/:projectId" element={<WorkspacePage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </SessionContext.Provider>
  );
}
