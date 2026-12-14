import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Minus, Plus, X } from 'lucide-react'
import { api, ApiError, errorMessage, type AnswerCitation } from '../api'
import { Button } from './ui/button'

type LoadedPage = { page: number; url: string; pages: number; highlighted: boolean; error?: string }

export function SourceViewer({ source, onClose }: { source: AnswerCitation; onClose: () => void }) {
  const [page, setPage] = useState(source.page)
  const [zoom, setZoom] = useState(100)
  const [loaded, setLoaded] = useState<LoadedPage>()
  const panel = useRef<HTMLElement>(null)
  const current = loaded?.page === page ? loaded : undefined

  useEffect(() => {
    panel.current?.focus({ preventScroll: true })
    panel.current?.scrollIntoView?.({ block: 'nearest' })
  }, [])

  useEffect(() => {
    if (!source.generation_id || !source.document_id) return
    const controller = new AbortController()
    let url: string | undefined
    void api.sourcePage(source, page, controller.signal).then(result => {
      if (controller.signal.aborted) return
      url = URL.createObjectURL(result.image)
      setLoaded({ page, url, pages: result.pages, highlighted: result.highlighted })
    }).catch(error => {
      if (controller.signal.aborted) return
      setLoaded({ page, url: '', pages: 0, highlighted: false, error: error instanceof ApiError && error.status === 404
        ? 'Document original indisponible.' : errorMessage(error) })
    })
    return () => {
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [source, page])

  return <aside className="source-viewer" aria-label="Visionneuse de source" ref={panel} tabIndex={-1}>
    <header className="viewer-toolbar"><strong>{source.filename}</strong>
      <Button variant="ghost" aria-label="Fermer la visionneuse" onClick={onClose}><X size={16} /></Button>
    </header>
    {!source.generation_id || !source.document_id ? <p role="status">Document original indisponible.</p>
      : current?.error ? <p role="alert">{current.error}</p>
        : <>
          <div className="viewer-toolbar">
            <Button variant="ghost" aria-label="Page précédente" disabled={!current || page <= 1}
              onClick={() => setPage(page - 1)}><ChevronLeft size={16} /></Button>
            <span>Page physique {page}{current && ` / ${current.pages}`}</span>
            <Button variant="ghost" aria-label="Page suivante" disabled={!current || page >= current.pages}
              onClick={() => setPage(page + 1)}><ChevronRight size={16} /></Button>
            <Button variant="ghost" aria-label="Réduire le zoom" disabled={zoom <= 50}
              onClick={() => setZoom(zoom - 25)}><Minus size={16} /></Button>
            <span>{zoom} %</span>
            <Button variant="ghost" aria-label="Agrandir le zoom" disabled={zoom >= 200}
              onClick={() => setZoom(zoom + 25)}><Plus size={16} /></Button>
          </div>
          {current ? <div className="viewer-page"><img src={current.url} alt={`Page physique ${page}`}
            style={{ width: `${zoom}%` }} /></div> : <p role="status">Chargement de la page…</p>}
          {current && page === source.page && <p className="hint">{current.highlighted
            ? 'Passage source surligné.' : 'Surlignage indisponible pour ce passage.'}</p>}
        </>}
    {source.document_id && source.generation_id && current && !current.error &&
      <a href={`/api/documents/${encodeURIComponent(source.document_id)}/generations/${encodeURIComponent(source.generation_id)}/source`}
        download>Télécharger l’original</a>}
    {source.supporting_excerpt && <details open><summary>Passage justificatif · Page {source.page}</summary>
      <p className="excerpt">{source.supporting_excerpt}</p>
    </details>}
  </aside>
}
