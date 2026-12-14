import { Activity, BrainCircuit, Database, RefreshCw, ScanText, Search } from 'lucide-react'
import { useWorkspace } from '../context'
import { ErrorNotice, Page, Skeleton } from '../components/shared'
import { Button } from '../components/ui/button'

export function System() {
  const { health, documents, refresh } = useWorkspace()
  return <Page title="État du système" description="Consultez la connexion et les composants de la recherche documentaire."
    actions={<Button variant="outline" disabled={health.loading || documents.loading} onClick={refresh}><RefreshCw size={16} /> Vérifier la connexion</Button>}>
    <div className="split">
      <section className="card section-card"><div className="section-heading"><span className="icon-box"><Activity size={19} /></span><div><h2>Connexion FastAPI</h2><p>Serveur local · port 8001</p></div></div>
        {health.loading ? <Skeleton /> : health.error ? <ErrorNotice message={health.error} /> :
          <dl><div><dt>État de l’API</dt><dd>{health.data?.status === 'ok' ? 'Disponible' : 'Indisponible'}</dd></div>
            <div><dt>Stockage configuré</dt><dd>{health.data?.backend === 'mongodb' ? 'MongoDB' : health.data?.backend === 'local' ? 'Local' : 'Inconnu'}</dd></div>
            <div><dt>Checkpoint V3 par défaut</dt><dd>{health.data?.model_checkpoint_exists ? 'Détecté' : 'Absent'}</dd></div></dl>}
      </section>
      <section className="card section-card"><div className="section-heading"><span className="icon-box"><Database size={19} /></span><div><h2>Stockage documentaire</h2><p>Lecture de l’inventaire indexé</p></div></div>
        {documents.loading ? <Skeleton /> : documents.error ? <ErrorNotice message={documents.error} /> : <p>L’inventaire est accessible.</p>}
      </section>
      <section className="card section-card"><div className="section-heading"><span className="icon-box"><Search size={19} /></span><h2>Moteurs de recherche</h2></div>
        <dl><div><dt>BM25</dt><dd>Classe les passages selon les mots de la requête.</dd></div><div><dt>Vecteur local</dt><dd>Compare les embeddings par similarité cosinus.</dd></div>
          <div><dt>MongoDB Atlas Vector Search</dt><dd>Interroge un index vectoriel Atlas configuré côté serveur.</dd></div></dl>
      </section>
      <section className="card section-card"><div className="section-heading"><span className="icon-box"><BrainCircuit size={19} /></span><h2>BiGRU · 128 dimensions</h2></div><p>Le modèle BiGRU V3 entraîné pour ce projet représente les passages et les requêtes par des vecteurs. La présence du checkpoint par défaut est vérifiée par FastAPI.</p></section>
      <section className="card section-card"><div className="section-heading"><span className="icon-box"><ScanText size={19} /></span><h2>Pipeline Indra OCR</h2></div>
        <p>Indra reconnaît le texte dans les photos et les PDF numérisés. L’indexation découpe le texte en passages, conserve leur numéro de page et calcule leurs embeddings BiGRU.</p>
      </section>
    </div>
  </Page>
}
