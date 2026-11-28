import type { ProjectDto } from '@forge/shared';
import { type FormEvent, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api } from '../api.js';

export function ProjectsPage() {
  const [projects, setProjects] = useState<ProjectDto[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    api
      .listProjects()
      .then((p) => setProjects(p.items))
      .catch((err: Error) => setError(err.message));
  }, []);

  async function create(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const project = await api.createProject(name.trim(), null);
      navigate(`/projects/${project.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur inconnue');
      setBusy(false);
    }
  }

  return (
    <section>
      <h1>Projets</h1>
      <form className="inline-form" onSubmit={create}>
        <label className="sr-only" htmlFor="project-name">
          Nom du projet
        </label>
        <input
          id="project-name"
          placeholder="Nom du nouveau projet"
          required
          maxLength={120}
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <button type="submit" disabled={busy || !name.trim()}>
          Créer
        </button>
      </form>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {projects === null && !error && (
        <p className="muted" role="status">
          Chargement des projets…
        </p>
      )}
      {projects?.length === 0 && (
        <p className="empty">Aucun projet pour l’instant. Créez-en un pour commencer.</p>
      )}
      <ul className="project-list">
        {projects?.map((p) => (
          <li key={p.id}>
            <Link to={`/projects/${p.id}`} className="card project-card">
              <strong>{p.name}</strong>
              <span className="muted small">
                Créé le {new Date(p.createdAt).toLocaleDateString('fr-FR')}
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
