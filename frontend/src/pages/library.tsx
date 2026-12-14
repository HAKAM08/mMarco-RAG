import { useState } from 'react'
import { BookOpen, FileText, RefreshCw, Search, Upload, X } from 'lucide-react'
import { toast } from 'sonner'
import { api, errorMessage, fileExtension, validateFile, type AnswerCitation } from '../api'
import { SourceViewer } from '../components/source-viewer'
import { useWorkspace } from '../context'
import { Dropzone, Empty, ErrorNotice, Page, Select, Skeleton, Spinner } from '../components/shared'
import { Button } from '../components/ui/button'

export function Library() {
  const { documents, refresh, uploads, addUpload } = useWorkspace()
  const [file, setFile] = useState<File>()
  const [method, setMethod] = useState('text')
  const [contrast, setContrast] = useState(false)
  const [query, setQuery] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [source, setSource] = useState<AnswerCitation>()
  const matching = documents.data?.filter(doc => doc.filename.toLocaleLowerCase('fr').includes(query.trim().toLocaleLowerCase('fr')))
  function selectFile(selected: File) {
    const invalid = validateFile(selected)
    setError(invalid)
    if (invalid) { setFile(undefined); return }
    setFile(selected)
    setMethod(fileExtension(selected.name) === 'pdf' ? 'text' : 'ocr')
  }
  async function upload() {
    if (!file || pending) return
    setPending(true)
    setError('')
    try {
      const result = method === 'intelligent' ? await api.uploadIntelligent(file, contrast) : await api.upload(file, method === 'ocr')
      addUpload(result)
      toast.success('Document indexé', { description: result.filename })
      setFile(undefined)
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setPending(false) }
  }
  return <Page title="Bibliothèque" description="Importez et consultez les documents disponibles pour la recherche."
    actions={<Button variant="outline" disabled={documents.loading} onClick={refresh}><RefreshCw size={16} /> Actualiser</Button>}>
    <section className="card section-card">
      <div className="section-heading"><div><h2>Importer un document</h2><p>Extraction directe pour un PDF texte, Indra OCR pour une image ou un PDF numérisé.</p></div></div>
      <Dropzone onFile={selectFile} disabled={pending} />
      {file && <form className="upload-form" onSubmit={event => { event.preventDefault(); void upload() }}>
        <div className="selected"><FileText size={18} /><strong>{file.name}</strong>
          <Button type="button" variant="ghost" className="icon-button" aria-label="Retirer le fichier" disabled={pending} onClick={() => { setFile(undefined); setError('') }}><X size={17} /></Button></div>
        {fileExtension(file.name) === 'pdf' && <fieldset disabled={pending}><Select label="Méthode d’extraction" value={method} onChange={setMethod}>
          <option value="text">PDF texte</option><option value="ocr">PDF numérisé · Indra OCR</option>
          <option value="intelligent">Analyse par page · Texte et OCR</option>
        </Select></fieldset>}
        {method === 'intelligent' && <label className="hint">
          <input type="checkbox" disabled={pending} checked={contrast} onChange={event => setContrast(event.target.checked)} />
          {' '}Renforcer le contraste des pages OCR (expérimental)
        </label>}
        {pending && <p role="status">{method === 'intelligent'
          ? 'Analyse des pages, reconnaissance si nécessaire, puis indexation.'
          : 'Extraction et indexation en cours.'}</p>}
        <Button type="submit" disabled={pending}>{pending ? <Spinner /> : <Upload size={17} />}{pending ? 'Indexation en cours…' : 'Indexer le document'}</Button>
      </form>}
      {error && <ErrorNotice message={error} />}
    </section>
    <section className="card section-card">
      <div className="section-heading"><div><h2>Documents indexés</h2><p>{documents.data ? documents.data.length + ' document(s)' : 'Inventaire du serveur'}</p></div>
        <label className="filter"><Search size={17} /><input type="search" aria-label="Filtrer par nom de fichier" placeholder="Filtrer par nom…" value={query} onChange={event => setQuery(event.target.value)} /></label></div>
      {documents.loading ? <><Skeleton /><Skeleton /></> : documents.error ? <ErrorNotice message={documents.error} /> : matching?.length ?
        <div className="table-wrap"><table><thead><tr><th scope="col">Fichier</th><th scope="col">Format</th><th scope="col">Passages</th><th scope="col">Extraction / pages avec texte</th></tr></thead>
          <tbody>{matching.map(doc => {
            const upload = uploads[doc.document_id]
            const processing = doc.processing ?? upload?.processing
            return <tr key={doc.document_id}>
              <th scope="row"><FileText size={17} />{doc.active_generation_id
                ? <Button type="button" variant="ghost" onClick={() => setSource({
                  citation_id: '', filename: doc.filename, page: 1,
                  document_id: doc.document_id, generation_id: doc.active_generation_id,
                  supporting_excerpt: '', extraction_method: null, truncated: false,
                })}>{doc.filename}</Button> : doc.filename}</th><td>{fileExtension(doc.filename).toUpperCase() || '—'}</td><td>{doc.chunks}</td>
              <td>{processing ? <details>
                <summary>{processing.pages.filter(page => page.methods.length).length} pages avec texte · {processing.pages.filter(page => page.methods.includes('indra_ocr')).length} avec OCR</summary>
                <ul>{processing.pages.map(page => <li key={page.page}>
                  Page {page.page} · {page.methods.includes('indra_ocr') ? 'OCR' : page.methods.length ? 'Texte PDF' : 'Sans texte indexé'}
                  {page.warnings.length ? ' · Extraction à vérifier' : ''}
                </li>)}</ul>
              </details> : upload ? (upload.extraction_method ? 'Indra OCR' : 'Texte PDF') + ' · ' + upload.pages_with_text : '—'}</td>
            </tr>
          })}</tbody></table></div> : <Empty icon={BookOpen} title={query ? 'Aucun fichier correspondant' : 'Aucun document indexé'}
          description={query ? 'Essayez un autre nom de fichier.' : 'Importez un fichier pour alimenter la bibliothèque.'} />}
    </section>
    {source && <SourceViewer key={source.generation_id} source={source} onClose={() => setSource(undefined)} />}
  </Page>
}
