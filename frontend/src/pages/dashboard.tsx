import { BookOpen, Database, FileStack, Files, ScanText, Search, Upload } from 'lucide-react'
import { Link } from 'react-router-dom'
import { fileExtension } from '../api'
import { useWorkspace } from '../context'
import { Empty, ErrorNotice, Page, Skeleton } from '../components/shared'
import { Button } from '../components/ui/button'

export function Dashboard() {
  const { documents, health, refresh } = useWorkspace()
  const entries = documents.data
  const formats = entries && new Set(entries.map(doc => fileExtension(doc.filename)).filter(Boolean)).size
  const metrics = [
    { label: 'Documents indexés', value: entries?.length, icon: Files },
    { label: 'Passages indexés', value: entries?.reduce((total, doc) => total + doc.chunks, 0), icon: FileStack },
    { label: 'Formats présents', value: formats, icon: ScanText },
    { label: 'Stockage configuré', value: health.data?.backend === 'mongodb' ? 'MongoDB' : health.data?.backend === 'local' ? 'Local' : undefined, icon: Database, loading: health.loading },
  ]
  return <Page title="Vue d’ensemble" description="Pilotez votre bibliothèque et retrouvez les passages utiles à vos recherches.">
    <section className="hero">
      <div className="hero-content"><span className="eyebrow"><BookOpen size={15} /> Recherche documentaire</span>
        <h2>Des documents aux<br /> <em>bonnes sources.</em></h2>
        <p>Indexez vos fichiers et explorez les passages qui éclairent vos questions.</p>
        <div className="actions"><Button asChild><Link to="/documents"><Upload size={17} /> Importer un document</Link></Button>
          <Button asChild variant="outline"><Link to="/recherche"><Search size={17} /> Lancer une recherche</Link></Button></div>
      </div>
      <div className="hero-art" aria-hidden="true"><div className="orbit orbit-outer" /><div className="orbit orbit-inner" />
        <div className="art-sheet art-sheet-back" /><div className="art-sheet art-sheet-front"><FileStack size={47} strokeWidth={1.25} /></div>
        <div className="art-node"><Search size={19} /></div></div>
    </section>
    <section className="metrics" aria-label="Indicateurs">
      {metrics.map(({ label, value, icon: Icon, loading }) => <div className="card metric" key={label}>
        <span className="icon-box"><Icon size={19} /></span><span>{label}</span>
        {(loading ?? documents.loading) ? <Skeleton /> : <strong>{value ?? '—'}</strong>}
      </div>)}
    </section>
    <section className="card section-card">
      <div className="section-heading"><div><h2>Bibliothèque indexée</h2><p>Documents disponibles pour la recherche.</p></div>
        <Button asChild variant="outline"><Link to="/documents">Voir la bibliothèque</Link></Button></div>
      {documents.loading ? <Skeleton /> : documents.error ? <><ErrorNotice message={documents.error} /><Button variant="outline" onClick={refresh}>Réessayer</Button></> :
        entries?.length ? <ul className="document-list">{entries.slice(0, 5).map(doc => <li key={doc.document_id}><FileStack size={18} /><strong>{doc.filename}</strong><span>{doc.chunks} passages</span></li>)}</ul> :
          <Empty icon={BookOpen} title="Votre bibliothèque est vide" description="Importez un premier document pour commencer." />}
    </section>
  </Page>
}
