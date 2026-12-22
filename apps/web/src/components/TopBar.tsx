import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { useSession } from '../session.js';
import { Mark } from './icons.js';
import { ThemeToggle } from './ThemeToggle.js';

export function TopBar({ children }: { children?: ReactNode }) {
  const { user, logout } = useSession();
  return (
    <header className="topbar">
      <Link to="/" className="brand" aria-label="Forge, tous les projets">
        <Mark />
        <span>Forge</span>
      </Link>
      <div className="topbar-main">{children}</div>
      <span className="muted small topbar-email">{user.email}</span>
      <ThemeToggle />
      <button type="button" className="quiet" onClick={() => void logout()}>
        Se déconnecter
      </button>
    </header>
  );
}
