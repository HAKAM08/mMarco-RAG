import { useRef, useState } from 'react'
import { BookOpen, ChevronDown, Search, Send, Trash2 } from 'lucide-react'
import { api, errorMessage, type AnswerCitation, type Mode, type AnswerResult, type SearchRequest, type SearchResult } from '../api'
import { useWorkspace } from '../context'
import { Empty, ErrorNotice, Page, Select, Spinner } from '../components/shared'
import { Button } from '../components/ui/button'
import { SourceViewer } from '../components/source-viewer'
import { ConversationWorkspace } from './conversation'
import { AnswerMarkdown } from '../components/answer-markdown'

type Action = 'search' | 'answer'
interface Turn {
  id: string
  action: Action
  request: SearchRequest
  response?: SearchResult
  answer?: AnswerResult
  error?: string
}
const modeLabels: Record<Mode, string> = { bm25: 'BM25', vector_atlas: 'MongoDB Atlas', vector_local: 'Vecteur local', hybrid: 'Hybride expérimental',

  bm25_l1: 'Recherche lexicale L1', research_dense: 'Recherche sémantique',
  research_hybrid: 'Recherche hybride V7', adaptive: 'Recherche adaptative',
 }

const fallbackLabels: Record<string, string> = {
  no_compatible_active_vectors: 'Aucun vecteur actif compatible',
  dense_unavailable: 'Moteur vectoriel indisponible',
  atlas_coverage_limit: 'Limite de couverture Atlas',
  atlas_index_unavailable_or_incompatible: 'Index Atlas indisponible ou incompatible',
  atlas_snapshot_coverage_unverified: 'Couverture Atlas non confirmée',
  atlas_operation_unavailable: 'Opération Atlas indisponible',
}

export function AnswerPanel({ result, openSource }: { result: AnswerResult; openSource: (source: AnswerCitation) => void }) {
  const sources = useRef(new Map<string, HTMLDetailsElement>())
  const numbering = new Map(result.citations.map((citation, index) => [citation.citation_id, index + 1]))
  const { requested_mode, effective_mode, fallback_reason } = result.retrieval
  const notices = {
    insufficient_evidence: result.answer ?? 'Les passages consultés sont insuffisants.',
    no_eligible_documents: 'Aucun contenu interrogeable dans les documents sélectionnés.',
    generation_unavailable: result.reason === 'provider_busy'
      ? 'Une génération est en cours. Réessayez dans un instant.'
      : 'Le modèle local est indisponible. La recherche de passages reste accessible.',
    generation_failed: result.reason === 'provider_timeout'
      ? 'Le délai de génération est dépassé.'
      : 'La génération a échoué. Réessayez dans un instant.',
    invalid_generated_response: 'La réponse du modèle a été rejetée lors de la validation.',
  }

  function citationButton(ref: string) {
    const number = numbering.get(ref)
    if (number === undefined) return undefined
    return <button type="button" className="citation answer-citation"
      aria-label={`Ouvrir la source ${number}`} onClick={() => {
        const item = result.citations[number - 1]
        if (item.generation_id && item.document_id) {
          openSource(item)
          return
        }
        const source = sources.current.get(ref)
        if (source) {
          source.open = true
          source.querySelector('summary')?.focus()
        }
      }}>[{number}]</button>
  }

  return <div className="results">
    <h2>Réponse IA</h2>
    {result.partial && <p className="hint">Réponse partielle · Certaines informations restent insuffisamment étayées.</p>}
    {result.conflict && <p className="hint">Sources contradictoires signalées dans la réponse.</p>}
    <p className="hint">Moteur demandé · {modeLabels[requested_mode]} / Moteur utilisé · {modeLabels[effective_mode]}</p>
    {fallback_reason && <p className="hint">Mode de secours utilisé · {fallbackLabels[fallback_reason] ?? 'Moteur demandé indisponible'}</p>}
    {result.status === 'answered' ? result.claims?.length
      ? result.claims.map(claim => <section className="answer-claim" key={claim.claim_id}>
        <AnswerMarkdown text={claim.text} />
        {claim.evidence_ids.map(ref => <span key={ref}>{citationButton(ref)}</span>)}
      </section>)
      : <AnswerMarkdown text={result.answer ?? ''} citation={citationButton} />
      : <p role="status">{notices[result.status]}</p>}
    {result.citations.map((citation, index) => <details key={citation.citation_id} className="source" ref={node => {
      if (node) sources.current.set(citation.citation_id, node)
      else sources.current.delete(citation.citation_id)
    }}>
      <summary><span className="citation">[{index + 1}]</span><span className="source-name">
        <strong>{citation.filename}</strong><small>Page {citation.page}{citation.extraction_method === 'indra_ocr' && ' · OCR'}
        {citation.truncated && ' · Extrait tronqué'}</small>
      </span><ChevronDown size={17} /></summary>
      <p className="excerpt">{citation.supporting_excerpt}</p>
      {citation.generation_id === null && <p className="hint">Document original indisponible.</p>}
      <Button variant="ghost" onClick={() => openSource(citation)}>Ouvrir la page source</Button>
    </details>)}
    {!!result.claims?.length && <details className="source"><summary>Détails des affirmations</summary>
      <ul>{result.claims.map(claim => <li key={claim.claim_id}>
        {claim.claim_id} · {claim.text} · Sources {claim.evidence_ids.map(ref => numbering.get(ref)).join(', ')}
        <small className="hint"> · {claim.verification === 'support_estimated' ? 'Correspondance textuelle estimée'
          : claim.verification === 'verification_unavailable' ? 'Support sémantique indéterminé'
            : 'Référence documentaire validée · Vérification sémantique non effectuée'}
          {claim.findings.includes('quantity_mismatch_warning') && ' · Écart numérique à examiner'}
          {claim.findings.includes('literal_date_not_found') && ' · Date au format ISO absente des extraits'}
        </small>
      </li>)}</ul>
    </details>}
  </div>
}

export function Research() {
  const [conversation, setConversation] = useState(false)
  return <>
    <div className="research-tabs" aria-label="Espace documentaire">
      <Button variant="ghost" aria-pressed={!conversation} onClick={() => setConversation(false)}>Recherche</Button>
      <Button variant="ghost" aria-pressed={conversation} onClick={() => setConversation(true)}>Assistant conversationnel</Button>
    </div>
    <div hidden={conversation}><PassageResearch /></div>
    {conversation && <ConversationWorkspace AnswerPanel={AnswerPanel} />}
  </>
}

function PassageResearch() {
  const { health, documents } = useWorkspace()
  const [turns, setTurns] = useState<Turn[]>([])
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<Mode>('bm25')
  const [action, setAction] = useState<Action>('search')
  const [scope, setScope] = useState('')
  const [source, setSource] = useState<AnswerCitation>()
  const [verifySupport, setVerifySupport] = useState(false)
  const [limits, setLimits] = useState({ search: '5', answer: '10' })
  const topK = limits[action]
  const documentId = scope || undefined
  const missingScope = !!scope && !documents.data?.some(document => document.document_id === scope)
  const [pending, setPending] = useState(false)
  const atlasUnavailable = health.data?.backend === 'local'
  const effectiveMode = atlasUnavailable && mode === 'vector_atlas' ? 'bm25' : mode
  const valid = !missingScope && query.trim().length >= 2 && query.trim().length <= 500 &&
    /^\d+$/.test(topK) && Number(topK) >= 1 && Number(topK) <= 20

  function save(value: Turn[]) {
    setTurns(value)
  }
  async function submit() {
    if (pending || !valid) return
    const turn: Turn = {
      id: globalThis.crypto.randomUUID?.() ?? String(Date.now()), action,
      request: { query: query.trim(), top_k: Number(topK), mode: effectiveMode, document_id: documentId },
    }
    setQuery('')
    setPending(true)
    setTurns([...turns, turn])
    try {
      if (turn.action === 'answer') {
        const { query: question, ...options } = turn.request
        const answer = await api.answer({ question, ...options, verify_support: verifySupport || undefined })
        save([...turns, { ...turn, answer }])
      } else {
        const response = await api.search(turn.request)
        save([...turns, { ...turn, response }])
      }
    } catch (failure) {
      save([...turns, { ...turn, error: errorMessage(failure) }])
    } finally { setPending(false) }
  }

  return <Page title="Recherche documentaire" description="Recherchez des passages ou générez une réponse à partir de vos documents."
    actions={turns.length > 0 && <Button variant="ghost" disabled={pending} onClick={() => { save([]); setSource(undefined) }}><Trash2 size={16} /> Effacer l’historique</Button>}>
    <section className="card section-card research">
      <form className="composer" onSubmit={event => { event.preventDefault(); void submit() }}>
        <label className="field"><span>Votre question</span><textarea value={query} onChange={event => setQuery(event.target.value)} rows={3} minLength={2} maxLength={500} required placeholder="Quels passages parlent de mon sujet de recherche ?" /></label>
        <div className="composer-options">
          <Select label="Action" value={action} onChange={value => setAction(value as Action)}>
            <option value="search">Recherche de passages</option><option value="answer">Réponse IA</option>
          </Select>
          <Select label="Document" value={documentId ?? ''} onChange={setScope}>
            <option value="">Tous mes documents</option>
            {missingScope && <option value={scope} disabled>Document sélectionné indisponible</option>}
            {documents.data?.map(document => <option key={document.document_id} value={document.document_id}>{document.filename}</option>)}
          </Select>
          <Select label="Moteur de recherche" value={effectiveMode} onChange={value => setMode(value as Mode)}>
            <option value="bm25">BM25 · mots-clés</option><option value="vector_atlas" disabled={atlasUnavailable}>MongoDB Atlas · vectoriel</option>
            <option value="vector_local">Vecteur local · cosinus</option>
            <option value="hybrid">Hybride expérimental · RRF</option>
          </Select>
          <label className="field top-k"><span>Passages (1–20)</span><input type="number" required min={1} max={20} step={1} value={topK} onChange={event => setLimits({ ...limits, [action]: event.target.value })} /></label>
          <Button type="submit" disabled={pending || !valid}>{pending ? <Spinner /> : <Send size={16} />}
            {pending ? 'En cours…' : action === 'answer' ? 'Générer une réponse' : 'Rechercher'}
          </Button>
        </div>
        {action === 'answer' && <label className="hint"><input type="checkbox" checked={verifySupport}
          onChange={event => setVerifySupport(event.target.checked)} /> Contrôles de cohérence expérimentaux</label>}
        {atlasUnavailable && <p className="hint">MongoDB Atlas requiert un stockage MongoDB et un index vectoriel configurés côté serveur.</p>}
      </form>
      {turns.length === 0 ? <Empty icon={Search} title="Explorez vos documents" description="Les résultats affichent le texte des sources, leur page et leur score." /> :
        <ol className="turns" aria-label="Historique de recherche">{[...turns].reverse().map(turn => <li key={turn.id}>
          <div className="question"><span>Vous</span><p>{turn.request.query}</p></div>
          {turn.error && <ErrorNotice message={turn.error} />}
          {!turn.error && !turn.response && !turn.answer && <p className="inline-status" role="status">
            <Spinner /> {turn.action === 'answer' ? 'Génération de la réponse…' : 'Recherche des passages…'}
          </p>}
          {turn.answer && <AnswerPanel result={turn.answer} openSource={setSource} />}
          {turn.response && <div className="results"><h2>Passages retrouvés <small>{modeLabels[turn.response.mode]} · {turn.response.results.length} résultat(s)</small></h2>
            {turn.response.requested_mode && <p className="hint">Mode de secours utilisé pour {modeLabels[turn.response.requested_mode]} ({turn.response.fallback_reason}).</p>}
            {turn.response.results.length === 0 && <Empty icon={BookOpen} title="Aucun passage trouvé" description="Essayez une autre formulation ou vérifiez que des documents sont indexés." />}
            {turn.response.results.map(passage => <div key={passage.chunk_id}>
              <details className="source">
              <summary><span className="citation">[{passage.rank}]</span><span className="source-name"><strong>{passage.filename}</strong><small>Page {passage.page} · Score {passage.score.toLocaleString('fr', { maximumFractionDigits: 5 })}</small><small className="source-teaser">{passage.text.slice(0, 150)}{passage.text.length > 150 && '…'}</small></span><ChevronDown size={17} /></summary>
              <p className="excerpt">{passage.text}</p>
              <p className="source-id">Référence [{passage.rank}] · {passage.chunk_id}</p>
              </details>
              {passage.document_id && passage.generation_id ? <Button type="button" variant="ghost"
                onClick={() => setSource({
                  citation_id: String(passage.rank), filename: passage.filename, page: passage.page,
                  document_id: passage.document_id, generation_id: passage.generation_id, chunk_id: passage.chunk_id,
                  supporting_excerpt: passage.text, extraction_method: null, truncated: false,
                })}>Visualiser le document · Page {passage.page}</Button>
                : <p className="hint">Document original indisponible.</p>}
            </div>)}
          </div>}
        </li>)}</ol>}
    </section>
    {source && <SourceViewer key={`${source.document_id}:${source.generation_id}:${source.chunk_id}`}
      source={source} onClose={() => setSource(undefined)} />}
  </Page>
}
