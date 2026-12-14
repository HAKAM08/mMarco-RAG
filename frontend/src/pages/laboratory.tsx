import { useEffect, useRef, useState } from 'react'
import { api, ApiError, errorMessage, type DiscussionComparison, type EvidenceAnchor,
  type Experiment, type LabPassage, type LabRuntime, type MetricRow, type ReviewCollection } from '../api'
import { ErrorNotice, Page, Select } from '../components/shared'
import { SourceViewer } from '../components/source-viewer'
import { Button } from '../components/ui/button'
import { useWorkspace } from '../context'

const labels: Record<string, string> = {
  replacement_development: 'Développement de remplacement', synthetic_document: 'Documents synthétiques',
  historical_validation: 'Validation historique', real_http: 'Vérification HTTP réelle',
  serving: 'En service', experimental: 'Expérimental', historical: 'Historique',
  healthy: 'Disponible', unknown: 'Non vérifié', unavailable: 'Indisponible', configured: 'Configuré',
  not_configured: 'Non configuré', missing: 'Absent', invalid: 'Invalide', complete: 'Complet',
}
const categories = {
  exact: 'Terme exact', definition: 'Définition', paraphrase: 'Paraphrase', numeric: 'Information numérique',
  table: 'Tableau', ocr: 'Passage OCR', columns: 'Colonnes', multi_passage: 'Plusieurs passages',
  multi_document: 'Plusieurs documents', followup: 'Question de suivi', unsupported: 'Question sans réponse',
}
const fmt = (value: number | null | undefined) => value == null ? '—' : value.toLocaleString('fr', { maximumFractionDigits: 3 })
const pct = (value: number) => `${fmt(value * 100)} %`

function MetricTable({ rows }: { rows: Record<string, MetricRow> }) {
  const columns = [...new Set(Object.values(rows).flatMap(row => Object.keys(row)))]
  return <div className="table-wrap"><table><thead><tr><th scope="col">Système</th>
    {columns.map(metric => <th scope="col" key={metric}>{metric}</th>)}</tr></thead>
  <tbody>{Object.entries(rows).map(([name, row]) => <tr key={name}><th scope="row">{name}</th>
    {columns.map(metric => <td key={metric}>{fmt(row[metric])}</td>)}</tr>)}</tbody></table></div>
}

function RecallBars({ rows, metric = 'Recall@5' }: { rows: Record<string, MetricRow>; metric?: string }) {
  return <ul className="lab-bars" aria-label={metric}>{Object.entries(rows).filter(([, value]) => metric in value).map(([name, value]) =>
    <li key={name}><span>{name}</span><meter min={0} max={1} value={value[metric]} aria-label={name} />
      <strong>{pct(value[metric])}</strong></li>)}</ul>
}

function Experiments({ rows }: { rows: Experiment[] }) {
  const [file, setFile] = useState<Experiment>()
  const dialog = useRef<HTMLDialogElement>(null)
  const [phase, setPhase] = useState('')
  const [corpus, setCorpus] = useState('')
  const [architecture, setArchitecture] = useState('')
  const [seed, setSeed] = useState('')
  const phases = [...new Set(rows.map(row => row.phase))]
  const corpora = [...new Set(rows.map(row => row.evaluation_type))]
  return <div className="lab-stack">
    <p className="hint">Les résultats sont groupés par expérience et corpus. Des dimensions identiques ne rendent pas deux espaces vectoriels compatibles.</p>
    <div className="composer-options">
      <Select label="Phase" value={phase} onChange={setPhase}><option value="">Toutes</option>{phases.map(item => <option key={item}>{item}</option>)}</Select>
      <Select label="Corpus" value={corpus} onChange={setCorpus}><option value="">Tous</option>{corpora.map(item => <option value={item} key={item}>{labels[item]}</option>)}</Select>
      <Select label="Architecture" value={architecture} onChange={setArchitecture}>
        <option value="">Toutes</option><option>BiGRUEncoderV2</option><option>TransformerEncoderV6</option>
      </Select>
      <Select label="Graine" value={seed} onChange={setSeed}><option value="">Toutes</option><option>44</option><option>45</option></Select>
    </div>
    {rows.filter(row => (!phase || row.phase === phase) && (!corpus || row.evaluation_type === corpus)).map(row => {
      const models = row.models?.filter(model => (!architecture || model.architecture === architecture) && (!seed || String(model.seed) === seed))
      if ((architecture || seed) && !models?.length) return null
      const recall = models?.length ? Object.fromEntries(models.map(model => [
        `${model.label} ${model.seed ?? ''}`.trim(), model.metrics,
      ])) : row.rankings
      return <details key={row.id} className="card section-card" open={row.id === 'retrieval-development'}>
        <summary><strong>{row.id}</strong> · Phase {row.phase} · {labels[row.evaluation_type] ?? row.evaluation_type}</summary>
        <p className="hint">{labels[row.status]} {row.reason && `· ${labels[row.reason]}`} {row.training_pool && `· ${row.training_pool}`}</p>
        {row.artifact_sha256 && <Button type="button" variant="ghost" onClick={() => {
          setFile(row)
          dialog.current?.showModal()
        }}>Visualiser le rapport</Button>}
        {recall && <><RecallBars rows={recall} /><MetricTable rows={recall} /></>}
        {!!models?.length && <div className="table-wrap"><table><thead><tr>
          {['Modèle', 'Paramètres', 'Séquence / dimension', 'Pas / exemples uniques', 'Passages/s', 'Encodage médian (ms)', 'Checkpoint (Mo)', 'Espace / checkpoint / tokenizer'].map(key => <th key={key}>{key}</th>)}
        </tr></thead><tbody>{models.map(model => <tr key={`${model.label}:${model.seed}`}>
          <th scope="row">{model.label} {model.seed} · {labels[model.status]}</th><td>{fmt(model.parameters)}</td>
          <td>{model.cap} / {model.dimensions}</td><td>{fmt(model.training_steps)} / {fmt(model.unique_examples)}</td>
          <td>{fmt(model.passages_per_second)}</td><td>{fmt(model.query_median_ms)}</td>
          <td>{fmt(model.checkpoint_bytes == null ? null : model.checkpoint_bytes / 1_000_000)}</td>
          <td className="lab-hash" title={model.checkpoint_sha256 ?? ''}>{model.embedding_space_id?.slice(0, 12)} / {model.checkpoint_sha256?.slice(0, 12)} / {model.tokenizer_sha256?.slice(0, 12)}</td>
        </tr>)}</tbody></table></div>}
        {!seed && !!Object.keys(row.seed_averages ?? {}).length && <><h3>Moyennes par régime</h3>
          <RecallBars rows={row.seed_averages ?? {}} /><MetricTable rows={row.seed_averages ?? {}} /></>}
        {row.designs && <><RecallBars rows={row.designs} metric="evidence_at_5" /><MetricTable rows={row.designs} /></>}
        {!!row.ocr?.length && <MetricTable rows={Object.fromEntries(row.ocr.map(({ preset, page, ...rest }) => [`Page ${page} · ${preset}`, rest]))} />}
        {!!Object.keys(row.controlled ?? {}).length && <><h3>Générateur simulé</h3><MetricTable rows={row.controlled ?? {}} /></>}
        {row.checks_total !== undefined && <p>{row.checks_passed} / {row.checks_total} vérifications HTTP réussies</p>}
        {row.artifact_sha256 && <p className="hint lab-hash">SHA-256 de l’artefact · {row.artifact_sha256}</p>}
        {row.identity?.ordered_corpus_sha256 && <p className="hint lab-hash">Empreinte du corpus · {row.identity.ordered_corpus_sha256}</p>}
      </details>
    })}
    <dialog ref={dialog} className="card section-card lab-file-viewer" aria-labelledby="lab-file-title"
      onClose={() => setFile(undefined)}>
      <header className="viewer-toolbar"><h2 id="lab-file-title">{file?.id ?? 'Rapport'}</h2>
        <form method="dialog"><Button type="submit" variant="ghost">Fermer</Button></form>
      </header>
      <p className="hint">Données du rapport accessibles dans le laboratoire.</p>
      {file && <pre tabIndex={0}>{JSON.stringify(file, null, 2)}</pre>}
    </dialog>
    <details className="card section-card"><summary>Courbes d’apprentissage et compromis qualité-latence</summary>
      <img className="lab-chart" loading="lazy" src="/api/laboratory/plots/training-v6" alt="Courbes d’apprentissage BiGRU et Transformer de la phase 6B" />
      <img className="lab-chart" loading="lazy" src="/api/laboratory/plots/training-compact" alt="Courbes du Transformer compact, graine 44, phase 6C" />
      <img className="lab-chart" loading="lazy" src="/api/laboratory/plots/retrieval-tradeoff" alt="Rappel de preuves par temps de recherche sur les corpus de la phase 8" />
    </details>
  </div>
}

export function Laboratory() {
  const { documents } = useWorkspace()
  const [section, setSection] = useState('Expériences')
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [runtime, setRuntime] = useState<LabRuntime>()
  const [collections, setCollections] = useState<ReviewCollection[]>([])
  const [document, setDocument] = useState('')
  const [question, setQuestion] = useState('')
  const [comparison, setComparison] = useState<DiscussionComparison>()
  const [source, setSource] = useState<LabPassage>()
  const [ocrPage, setOcrPage] = useState<LabPassage>()
  const [ocr, setOcr] = useState<Awaited<ReturnType<typeof api.labOcr>>>()
  const [evidence, setEvidence] = useState<EvidenceAnchor[]>([])
  const [collectionId, setCollectionId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [access, setAccess] = useState<'loading' | 'granted' | 'denied' | 'error'>('loading')
  const collection = collections.find(item => item.id === collectionId)

  useEffect(() => {
    let active = true
    api.experiments().then(result => {
      if (active) { setExperiments(result); setAccess('granted') }
    }).catch(failure => {
      if (!active) return
      setAccess(failure instanceof ApiError && failure.status === 403 ? 'denied' : 'error')
      setError(errorMessage(failure))
    })
    return () => { active = false }
  }, [])

  async function run(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    try { await action() } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false) }
  }

  function selectSection(value: string) {
    setSection(value)
    if (value === 'Observabilité') void run(async () => setRuntime(await api.labRuntime()))
    if (value === 'Évaluation documentaire') void run(async () => setCollections(await api.labCollections()))
  }

  return <Page title="Laboratoire IA" description="Expériences, évaluation documentaire et état du service local.">
    {access === 'loading' && <p role="status">Vérification de l’accès…</p>}
    {access === 'denied' && <ErrorNotice message="Ce compte n’a pas accès au laboratoire." />}
    {(access === 'error' || access === 'granted') && error && <ErrorNotice message={error} />}
    {access === 'granted' && <>
      <nav className="composer-options" aria-label="Sections du laboratoire">
        {['Expériences', 'Comparaison', 'Évaluation documentaire', 'Observabilité'].map(value =>
          <Button key={value} variant={section === value ? 'default' : 'ghost'} aria-pressed={section === value}
            disabled={busy} onClick={() => selectSection(value)}>{value}</Button>)}
      </nav>
      {busy && <p role="status">Traitement en cours…</p>}
      {section === 'Expériences' && <Experiments rows={experiments} />}
      {section === 'Comparaison' && <div className="lab-stack">
        <form className="card section-card lab-stack" onSubmit={event => {
          event.preventDefault()
          void run(async () => setComparison(await api.labCompare({ document_id: document, question, depth: 5 })))
        }}>
          <Select label="Document" value={document} onChange={setDocument}><option value="">Sélectionner</option>
            {documents.data?.map(item => <option key={item.document_id} value={item.document_id}>{item.filename}</option>)}</Select>
          <label className="field"><span>Question</span><input required maxLength={500} value={question} onChange={event => setQuestion(event.target.value)} /></label>
          <Button type="submit" disabled={busy || !document}>Comparer les classements</Button>
        </form>
        {comparison && <><p className="hint">Génération {comparison.generation_id} · {comparison.total_chunks} passages. {Object.entries(comparison.compatible_chunks).map(([model, count]) =>
          `${model} : ${count} compatibles`).join(' · ')}</p>
        {comparison.results.map(result => <details className="card section-card" key={result.strategy}>
          <summary>{result.strategy} · {result.effective_mode ?? 'Indisponible'} · {fmt(result.milliseconds)} ms</summary>
          {result.fallback && <p className="hint">Repli · {result.fallback}</p>}
          {result.encoder && <p>{result.encoder}</p>}
          {result.metrics && <MetricTable rows={{ [result.strategy]: result.metrics }} />}
          <ol>{result.passages.map(passage => <li key={passage.chunk_id} className="lab-passage">
            <p>Rang {passage.rank} · Page {passage.page}</p><p className="excerpt">{passage.supporting_excerpt}</p>
            <Button variant="ghost" onClick={() => setSource(passage)}>Voir la source</Button>
            <Button variant="ghost" disabled={evidence.length >= 6 || evidence.some(item => item.chunk_id === passage.chunk_id &&
              item.generation_id === passage.generation_id)} onClick={() => {
              if (!passage.document_id || !passage.generation_id || !passage.chunk_id) return
              setEvidence(items => [...items, { document_id: passage.document_id!, generation_id: passage.generation_id!,
                chunk_id: passage.chunk_id!, page: passage.page, excerpt: passage.supporting_excerpt.trim(), group: `preuve-${items.length + 1}` }])
            }}>Préparer une annotation</Button>
            <Button variant="ghost" onClick={() => {
              setOcrPage(passage); setOcr(undefined); selectSection('Évaluation documentaire')
            }}>Évaluer l’OCR</Button>
            {Boolean(passage.branch) && <details><summary>Contributions des branches</summary><pre>{JSON.stringify(passage.branch, null, 2)}</pre></details>}
          </li>)}</ol>
        </details>)}</>}
      </div>}
      {section === 'Évaluation documentaire' && <div className="lab-stack">
        <form className="card section-card composer-options" onSubmit={event => {
          event.preventDefault()
          const data = new FormData(event.currentTarget)
          void run(async () => {
            const item = await api.labCreate({ title: String(data.get('title')), split: data.get('split') === 'final' ? 'final' : 'development' })
            setCollectionId(item.id); setCollections(await api.labCollections())
          })
        }}>
          <label className="field"><span>Nom de collection</span><input name="title" required minLength={2} maxLength={100} /></label>
          <label className="field"><span>Jeu d’évaluation</span><select name="split"><option value="development">Développement</option>
            <option value="final">Final indépendant</option></select></label>
          <Button disabled={busy} type="submit">Créer la collection</Button>
        </form>
        <Select label="Collection" value={collectionId} onChange={setCollectionId}><option value="">Sélectionner</option>
          {collections.map(item => <option key={item.id} value={item.id}>{item.title} · {item.split} · v{item.version}</option>)}</Select>
        {collection && <div className="card section-card lab-stack">
          <h2>{collection.title}</h2>
          {collection.dataset_sha256 && <p className="lab-hash">Collection gelée · {collection.dataset_sha256}</p>}
          {collection.status === 'frozen' ? <Button disabled={busy} type="button" onClick={() => void run(async () => {
            const next = await api.labCreate({ title: collection.title, split: collection.split, supersedes: collection.id })
            setCollections(await api.labCollections()); setCollectionId(next.id)
          })}>Créer une nouvelle version</Button> : <>
            <form className="lab-stack" onSubmit={event => {
              event.preventDefault()
              const data = new FormData(event.currentTarget)
              void run(async () => {
                await api.labAdd(collection.id, { question: String(data.get('question')), criteria: String(data.get('criteria')),
                  category: String(data.get('category')), answerable: evidence.length > 0, evidence,
                  document_scope: !evidence.length && comparison ? [{
                    document_id: comparison.document_id, generation_id: comparison.generation_id,
                  }] : [] })
                setEvidence([]); setCollections(await api.labCollections())
              })
            }}>
              <label className="field"><span>Question à annoter</span><input name="question" defaultValue={question} required maxLength={500} /></label>
              <label className="field"><span>Critères de réponse</span><textarea name="criteria" required maxLength={700} /></label>
              <label className="field"><span>Catégorie</span><select name="category">{Object.entries(categories).map(([value, label]) =>
                <option key={value} value={value}>{label}</option>)}</select></label>
              <p className="hint">{evidence.length ? 'Preuves issues de la comparaison.' : 'Sans extrait sélectionné, la question est enregistrée comme sans réponse.'}</p>
              {evidence.map((anchor, index) => <div key={`${anchor.generation_id}:${anchor.chunk_id}`}>
                <p>Page {anchor.page}</p><p className="excerpt">{anchor.excerpt}</p>
                <label className="field"><span>Groupe de preuve</span><input value={anchor.group} maxLength={24}
                  onChange={event => setEvidence(items => items.map((item, position) =>
                    index === position ? { ...item, group: event.target.value } : item))} /></label>
                <Button type="button" variant="ghost" onClick={() => setEvidence(items => items.filter((_, position) => position !== index))}>Retirer</Button>
              </div>)}
              <Button type="submit" disabled={busy}>Ajouter le brouillon</Button>
            </form>
            <form className="composer-options" onSubmit={event => {
              event.preventDefault()
              const protocol = String(new FormData(event.currentTarget).get('protocol'))
              void run(async () => { await api.labFreeze(collection.id, protocol); setCollections(await api.labCollections()) })
            }}>
              <label className="field"><span>Protocole à figer</span><input name="protocol" required minLength={12} maxLength={1500} /></label>
              <Button type="submit" disabled={busy}>Geler la collection</Button>
            </form>
          </>}
          {collection.cases.map(item => <details key={item.id}><summary>{item.draft.question} · {item.reviews.length} avis</summary>
            <p>{item.draft.criteria}</p>
            {item.draft.evidence.map((row, index) => <p key={index}>Page {row.page} · {row.excerpt}</p>)}
            {collection.status !== 'frozen' && <form className="composer-options" onSubmit={event => {
              event.preventDefault()
              const data = new FormData(event.currentTarget)
              const decision = String(data.get('decision'))
              const current = [...item.reviews].reverse().find(review => review.correction)?.correction ?? item.draft
              const correction = decision === 'correct' ? { question: current.question, category: current.category,
                criteria: String(data.get('correction')) || current.criteria,
                document_scope: evidence.length ? [] : current.document_scope?.map(({ document_id, generation_id }) =>
                  ({ document_id, generation_id })),
                evidence: evidence.length ? evidence : current.evidence.map(
                  ({ document_id, generation_id, chunk_id, page, group, excerpt }) =>
                    ({ document_id, generation_id, chunk_id, page, group, excerpt })),
                answerable: evidence.length > 0 || current.answerable } : undefined
              void run(async () => {
                await api.labReview(collection.id, item.id, { decision, correction, confidence: Number(data.get('confidence')),
                  note: String(data.get('note')), adjudicated: data.has('adjudicated') })
                setCollections(await api.labCollections())
              })
            }}>
              <label className="field"><span>Décision humaine</span><select name="decision"><option value="accept">Accepter</option>
                <option value="reject">Rejeter</option><option value="correct">Corriger</option></select></label>
              <label className="field"><span>Confiance (1 à 5)</span><input type="number" name="confidence" min={1} max={5} defaultValue={3} required /></label>
              <label className="field"><span>Note de revue</span><input name="note" minLength={3} maxLength={500} required /></label>
              <label className="field"><span>Critères corrigés</span><input name="correction" maxLength={700} /></label>
              <label><input type="checkbox" name="adjudicated" /> Adjudication terminée</label>
              <Button type="submit" disabled={busy}>Enregistrer l’avis</Button>
              {item.reviews.at(-1)?.adjudicated && item.reviews.at(-1)?.decision !== 'reject' && collection.split === 'development' &&
                <Button type="button" variant="ghost" disabled={busy} onClick={() => void run(async () => {
                  const current = [...item.reviews].reverse().find(review => review.correction)?.correction ?? item.draft
                  if (!current.evidence.length) return
                  const result = await api.labCompare({ question: current.question, document_id: current.evidence[0].document_id,
                    collection_id: collection.id, case_id: item.id, depth: 5 })
                  setComparison(result); setSection('Comparaison')
                })}>Mesurer le classement</Button>}
            </form>}
          </details>)}
        </div>}
        {ocrPage && <form className="card section-card lab-stack" onSubmit={event => {
          event.preventDefault()
          const reference = String(new FormData(event.currentTarget).get('reference'))
          void run(async () => setOcr(await api.labOcr(ocrPage, reference)))
        }}>
          <h2>Évaluation OCR · Page {ocrPage.page}</h2>
          <Button type="button" variant="ghost" onClick={() => setSource(ocrPage)}>Voir la page originale</Button>
          <label className="field"><span>Transcription de référence</span><textarea name="reference" required maxLength={2500} /></label>
          <label><input type="checkbox" required /> Transcription indépendante vérifiée</label>
          <Button type="submit" disabled={busy}>Comparer les extractions</Button>
          {ocr && <><p>{ocr.normalization}</p>{ocr.results.map(item => <details key={item.method}>
            <summary>{item.method} · {item.status} · CER {fmt(item.cer)} · WER {fmt(item.wer)}</summary>
            <p className="excerpt">{item.text}</p><p>{fmt(item.milliseconds)} ms · Rappel numérique {fmt(item.numerical_token_recall)} · Accents {fmt(item.accent_character_recall)}</p>
          </details>)}</>}
        </form>}
      </div>}
      {section === 'Observabilité' && <div className="card section-card lab-stack">
        <Button disabled={busy} onClick={() => void run(async () => setRuntime(await api.labRuntime()))}>Actualiser</Button>
        {runtime && <><dl><dt>FastAPI</dt><dd>{labels[runtime.fastapi]}</dd><dt>Stockage · {runtime.backend}</dt><dd>{labels[runtime.storage]}</dd>
          <dt>Ollama · {runtime.ollama.model}</dt><dd>{labels[runtime.ollama.status]}</dd><dt>Indra OCR</dt><dd>{labels[runtime.ocr]}</dd></dl>
          <ul>{runtime.models.map(model => <li key={model.id}>{model.id} · {model.available ? 'Fichiers présents' : 'Fichiers indisponibles'}</li>)}</ul>
          <MetricTable rows={Object.fromEntries(Object.entries(runtime.operations).map(([key, operation]) => [key, {
            actives: operation.active, échantillons: operation.samples, p50_ms: operation.p50_ms ?? 0, p95_ms: operation.p95_ms ?? 0,
            échecs: operation.outcomes.failed ?? 0, annulations: operation.outcomes.cancelled ?? 0,
          }]))} /></>}
      </div>}
      {source && <SourceViewer key={`${source.generation_id}:${source.page}:${source.chunk_id}`} source={source} onClose={() => setSource(undefined)} />}
    </>}
  </Page>
}
