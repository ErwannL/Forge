import type { ProjectDto } from '@forge/shared';
import { type FormEvent, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api } from '../api.js';
import { ProjectCover } from '../components/ProjectCover.js';
import { StudioStrip } from '../components/StudioStrip.js';
import { TopBar } from '../components/TopBar.js';
import { describeError } from '../lib/errors.js';
import { formatWhen } from '../lib/format.js';

/** Each cover costs a request, so only the most recent projects show one. */
const COVERS = 12;

export function ProjectsPage() {
  const [projects, setProjects] = useState<ProjectDto[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    document.title = 'Projets · Forge';
    api
      .listProjects()
      .then((p) => setProjects(p.items))
      .catch((err: unknown) => setError(describeError(err)));
  }, []);

  async function create(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const project = await api.createProject(name.trim(), null);
      navigate(`/projects/${project.id}`);
    } catch (err) {
      setError(describeError(err));
      setBusy(false);
    }
  }

  return (
    <>
      <TopBar />
      <main className="projects">
        <header className="projects-head">
          <h1>Projets</h1>
          <form className="inline-form" onSubmit={create}>
            <label className="sr-only" htmlFor="project-name">
              Nom du projet
            </label>
            <input
              id="project-name"
              type="text"
              placeholder="Nom du nouveau projet"
              required
              maxLength={120}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
            <button type="submit" className="primary" disabled={busy || !name.trim()}>
              {busy ? 'Création…' : 'Créer'}
            </button>
          </form>
        </header>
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
          <section className="first-project">
            <h2>Donnez un nom à votre premier projet</h2>
            <p className="muted">
              Un projet rassemble vos fichiers et tout ce que vous créez dans les six studios.
            </p>
            <StudioStrip />
          </section>
        )}
        <ul className="project-list">
          {projects?.map((p, i) => (
            <li key={p.id}>
              <Link to={`/projects/${p.id}`} className="project-card">
                {i < COVERS && <ProjectCover projectId={p.id} />}
                <strong>{p.name}</strong>
                {p.description && <span className="muted">{p.description}</span>}
                <span className="muted small">Créé {formatWhen(p.createdAt)}</span>
              </Link>
            </li>
          ))}
        </ul>
      </main>
    </>
  );
}
