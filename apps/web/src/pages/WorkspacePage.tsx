import { Link, useParams } from 'react-router-dom';
import { Studio } from '../components/Studio.js';
import { TopBar } from '../components/TopBar.js';
import { useProjectData } from '../hooks/useProjectData.js';

export function WorkspacePage() {
  const { projectId = '' } = useParams();
  // Remounting per project keeps files, drafts and polling of two projects apart.
  return <Workspace key={projectId} projectId={projectId} />;
}

function Workspace({ projectId }: { projectId: string }) {
  const data = useProjectData(projectId);
  const { loaded, error, load } = data;
  return (
    <>
      <TopBar>
        <nav className="crumbs" aria-label="Fil d’Ariane">
          <Link to="/">Projets</Link>
          <span aria-hidden="true">/</span>
          <span className="crumb-current">{loaded?.project.name ?? '…'}</span>
        </nav>
      </TopBar>
      <main className="workspace">
        {error && (
          <div role="alert" className="banner">
            <p>{error}</p>
            <button type="button" className="secondary" onClick={() => void load()}>
              Réessayer
            </button>
          </div>
        )}
        {loaded ? (
          <Studio projectId={projectId} models={loaded.models} data={data} />
        ) : (
          !error && <Skeleton />
        )}
      </main>
    </>
  );
}

function Skeleton() {
  return (
    <div className="skeleton" role="status">
      <span className="sr-only">Chargement du projet…</span>
      <i />
      <i />
      <i />
    </div>
  );
}
