import { useEffect, useRef, useState, type ComponentType, type FormEvent } from 'react'
import { api, errorMessage, type AnswerCitation, type AnswerDetail, type AnswerResult,
  type Conversation, type Mode, type ResearchModel } from '../api'
import { SourceViewer } from '../components/source-viewer'
import { ErrorNotice, Page, Select } from '../components/shared'
import { Button } from '../components/ui/button'
import { useWorkspace } from '../context'

const stages: Record<string, string> = {
  queued: 'En attente', analyzing: 'Analyse de la question', reformulating: 'Reformulation',
  searching: 'Recherche dans les documents', recovering: 'Recherche de passages supplémentaires',
  preparing_context: 'Préparation des extraits', generating: 'Génération de la réponse',
  validating: 'Validation des citations', cancelled: 'Génération annulée',
  interrupted: 'Génération interrompue', error: 'La génération a échoué',
}
const models: Record<ResearchModel, string> = {
  'v7-bigru': 'BiGRU V7', 'v7-compact': 'Transformer compact V7', 'v6-full': 'Transformer V6',
}

export function ConversationWorkspace({ AnswerPanel }: {
  AnswerPanel: ComponentType<{ result: AnswerResult; openSource: (source: AnswerCitation) => void }>
}) {
  const { documents } = useWorkspace()
  const [list, setList] = useState<Conversation[]>([])
  const [active, setActive] = useState<Conversation>()
  const [source, setSource] = useState<AnswerCitation>()
  const [question, setQuestion] = useState('')
  const [scope, setScope] = useState('')
  const [mode, setMode] = useState<Mode>('bm25')
  const [detail, setDetail] = useState<AnswerDetail>('detailed')
  const [model, setModel] = useState<ResearchModel>('v7-bigru')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const [reformulate, setReformulate] = useState(false)
  const [recover, setRecover] = useState(false)
  const [availability, setAvailability] = useState<{ id: string; available: boolean }[]>([])
  const [coverage, setCoverage] = useState<{ status: string; completed_chunks?: number; expected_chunks?: number }>()
  const pending = active?.messages?.find(message => message.status === 'running')
  const activeId = active?.id
  const transcript = useRef<HTMLOListElement>(null)
  const nearBottom = useRef(true)
  const latestSources = active?.messages?.slice().reverse().find(message => message.result?.citations.length)?.result?.citations

  useEffect(() => {
    const element = transcript.current
    if (element && nearBottom.current) element.scrollTop = element.scrollHeight
  }, [active])

  useEffect(() => {
    let current = true
    void api.conversations().then(value => { if (current) setList(value) })
      .catch(failure => { if (current) setError(errorMessage(failure)) })
    return () => { current = false }
  }, [])

  useEffect(() => {
    if (!activeId || !pending?.id) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function poll(id: string) {
      try {
        const conversation = await api.conversation(id, controller.signal)
        if (controller.signal.aborted) return
        setActive(previous => previous?.id === id && previous.messages?.some(m => m.status === 'running')
          ? conversation : previous)
      } catch (failure) {
        if (!controller.signal.aborted) setError(errorMessage(failure))
      }
      if (!controller.signal.aborted) timer = setTimeout(() => { void poll(id) }, 800)
    }
    timer = setTimeout(() => { void poll(activeId) }, 500)
    return () => { clearTimeout(timer); controller.abort() }
  }, [activeId, pending?.id])

  useEffect(() => {
    if (!advanced) return
    let current = true
    void api.retrievalModels().then(value => { if (current) setAvailability(value) }).catch(() => undefined)
    return () => { current = false }
  }, [advanced])

  useEffect(() => {
    if (!advanced || !scope) return
    let current = true
    let timer: ReturnType<typeof setTimeout>
    async function pollEmbedding() {
      try {
        const result = await api.embeddings(scope)
        if (current) setCoverage(result.models[model])
      } catch (failure) {
        if (current) setError(errorMessage(failure))
      }
      if (current) timer = setTimeout(() => { void pollEmbedding() }, 1500)
    }
    void pollEmbedding()
    return () => { current = false; clearTimeout(timer) }
  }, [scope, model, advanced])

  async function invoke(operation: () => Promise<void>) {
    if (busy) return
    setBusy(true)
    setError('')
    try { await operation() } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false) }
  }

  function open(item: Conversation) {
    nearBottom.current = true
    setActive(item)
    setScope(item.document_id ?? '')
    setCoverage(undefined)
    setSource(undefined)
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (pending || question.trim().length < 2) return
    await invoke(async () => {
      let id = activeId
      if (!id) {
        const item = await api.createConversation(question.trim().slice(0, 90))
        setList(previous => [item, ...previous])
        setActive(item)
        id = item.id
      }
      const item = await api.sendMessage(id, {
        question: question.trim(), mode, detail, model, top_k: 10,
        document_id: scope || undefined, recover_evidence: recover, reformulate,
      })
      setQuestion('')
      setActive(item)
    })
  }

  return <Page title="Assistant conversationnel" description="Posez vos questions et retrouvez les passages cités.">
    <div className="conversation-layout">
      <aside className="card section-card" aria-label="Discussions">
        <Button variant="ghost" disabled={busy} onClick={() => open({ id: '', title: '', document_id: null })}>Nouvelle discussion</Button>
        <ul className="conversation-list">{list.map(item => <li key={item.id}>
          <button type="button" disabled={busy} aria-current={activeId === item.id ? 'true' : undefined}
            onClick={() => void invoke(async () => open(await api.conversation(item.id)))}>{item.title}</button>
        </li>)}</ul>
        {activeId && active && <>
          <form onSubmit={event => {
            event.preventDefault()
            const title = String(new FormData(event.currentTarget).get('title')).trim()
            if (title) void invoke(async () => {
              const renamed = await api.renameConversation(activeId, title)
              setActive(renamed)
              setList(items => items.map(item => item.id === activeId ? renamed : item))
            })
          }}>
            <label className="field"><span>Titre de la discussion</span><input key={activeId} name="title"
              defaultValue={active.title} maxLength={120} required /></label>
            <Button type="submit" variant="ghost" disabled={busy}>Renommer</Button>
          </form>
          <Button variant="ghost" disabled={busy} onClick={() => {
            if (window.confirm('Supprimer cette discussion ?')) void invoke(async () => {
              await api.deleteConversation(activeId)
              setList(items => items.filter(item => item.id !== activeId))
              setActive(undefined)
              setSource(undefined)
            })
          }}>Supprimer</Button>
        </>}
      </aside>
      <section className="card section-card">
        {error && <ErrorNotice message={error} />}
        <ol ref={transcript} className="turns conversation-transcript" aria-label="Messages de la discussion"
          onScroll={event => {
            const element = event.currentTarget
            nearBottom.current = element.scrollHeight - element.scrollTop - element.clientHeight < 100
          }}>{active?.messages?.map(message => <li key={message.id}>
          {message.role === 'user' ? <div className="question"><span>Vous</span><p>{message.text}</p></div> : <>
            {message.result && <AnswerPanel result={message.result} openSource={setSource} />}
            {message.note && <p role="status">{message.note}</p>}
            {message.stage && stages[message.stage] && <p role="status">{stages[message.stage]}</p>}
            {advanced && message.retrieval_query && <p className="hint">{message.retrieval_query}</p>}
            {advanced && message.result?.retrieval.routing && <p className="hint">
              {message.result.retrieval.routing.selected_model && models[message.result.retrieval.routing.selected_model]}
            </p>}
            {activeId && <div className="conversation-actions">
              {message.status === 'running'
                ? <Button variant="ghost" disabled={busy} onClick={() => void invoke(async () =>
                  setActive(await api.messageAction(activeId, message.id, 'cancel')))}>Arrêter</Button>
                : <>
                  <Button variant="ghost" disabled={!!pending || busy} onClick={() => void invoke(async () =>
                    setActive(await api.messageAction(activeId, message.id, 'regenerate')))}>Régénérer</Button>
                  {message.result?.status === 'answered' && <>
                    <Button variant="ghost" disabled={!!pending || busy} onClick={() => void invoke(async () =>
                      setActive(await api.messageAction(activeId, message.id, 'expand')))}>Développer la réponse</Button>
                    <Button variant="ghost" onClick={() => void invoke(async () =>
                      navigator.clipboard.writeText(message.result?.answer ?? ''))}>Copier</Button>
                  </>}
                </>}
            </div>}
          </>}
        </li>)}</ol>
        <form className="composer" onSubmit={event => void submit(event)}>
          <label className="field"><span>Votre question</span><textarea rows={3} value={question}
            minLength={2} maxLength={500} required onChange={event => setQuestion(event.target.value)} /></label>
          <div className="composer-options">
            <Select label="Document" value={scope} onChange={value => { setScope(value); setCoverage(undefined) }}>
              <option value="">Tous mes documents</option>
              {documents.data?.map(doc => <option key={doc.document_id} value={doc.document_id}>{doc.filename}</option>)}
            </Select>
            <Select label="Niveau de détail" value={detail} onChange={value => setDetail(value as AnswerDetail)}>
              <option value="concise">Concis</option><option value="detailed">Détaillé</option>
              <option value="comprehensive">Approfondi</option>
            </Select>
            <Button type="submit" disabled={busy || !!pending || question.trim().length < 2}>Envoyer</Button>
          </div>
          <label className="hint"><input type="checkbox" checked={advanced} onChange={event => {
            setAdvanced(event.target.checked)
            if (!event.target.checked) { setMode('bm25'); setRecover(false); setReformulate(false) }
          }} /> Options de recherche expérimentales</label>
          {advanced && <div className="composer-options">
            <Select label="Recherche" value={mode} onChange={value => setMode(value as Mode)}>
              <option value="bm25">Lexicale</option><option value="bm25_l1">Lexicale L1</option>
              <option value="research_dense">Sémantique</option><option value="research_hybrid">Hybride</option>
              <option value="adaptive">Adaptative</option>
            </Select>
            <Select label="Modèle sémantique" value={model} onChange={value => {
              setModel(value as ResearchModel); setCoverage(undefined)
            }}>
              {Object.entries(models).map(([id, label]) => <option key={id} value={id}
                disabled={availability.some(item => item.id === id && !item.available)}>{label}</option>)}
            </Select>
            <label><input type="checkbox" checked={reformulate}
              onChange={event => setReformulate(event.target.checked)} /> Reformuler les suivis avec le modèle local</label>
            <label><input type="checkbox" checked={recover}
              onChange={event => setRecover(event.target.checked)} /> Chercher des passages supplémentaires</label>
            {scope && coverage && <div role="status">
              {coverage.status === 'published' ? 'Index compatible disponible' : coverage.status === 'running'
                ? `Indexation en cours · ${coverage.completed_chunks}/${coverage.expected_chunks}`
                : 'Index compatible indisponible · recherche lexicale disponible'}
              {coverage.status !== 'published' && <Button type="button" variant="ghost" disabled={busy}
                onClick={() => void invoke(async () => {
                  await api.reindex(scope, model, coverage.status === 'running' ? 'cancel' : 'reindex')
                })}>{coverage.status === 'running' ? 'Annuler l’indexation' : 'Indexer ce document'}</Button>}
            </div>}
          </div>}
        </form>
      </section>
      {!!latestSources?.length && <aside className="card section-card conversation-evidence" aria-label="Sources de la dernière réponse">
        <h2>Sources</h2>
        {latestSources.map((citation, index) => <details className="source" key={citation.citation_id}>
          <summary>{index + 1}. {citation.filename} · Page {citation.page}</summary>
          <p className="excerpt">{citation.supporting_excerpt}</p>
          <Button type="button" variant="ghost" onClick={() => setSource(citation)}>Voir la page</Button>
        </details>)}
      </aside>}
      {source &&
        <SourceViewer key={`${source.document_id}:${source.generation_id}:${source.chunk_id}`}
          source={source} onClose={() => setSource(undefined)} />}
    </div>
  </Page>
}
