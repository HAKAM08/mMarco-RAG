import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { App } from './app'
import { api, bindWorkspace } from './api'
import type { AnswerResult } from './api'

const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), {
  status, headers: { 'Content-Type': 'application/json' },
})

beforeEach(() => {
  bindWorkspace(null)
  sessionStorage.clear()
  vi.stubGlobal('scrollTo', vi.fn())
})
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const user = { user_id: 'workspace-a', full_name: 'Amina Test', email: 'amina@example.test' }
function workspaceFetch(fetcher: (url: string, options?: RequestInit) => Promise<Response>) {
  vi.stubGlobal('fetch', (url: string, options?: RequestInit) => {
    if (url === '/api/auth/me') return Promise.resolve(json(user))
    if (url === '/api/auth/csrf') return Promise.resolve(json({ csrf_token: 'csrf-fixture' }))
    return fetcher(url === '/api/system/status' ? '/api/health' : url, options)
  })
}

const answerFixture: AnswerResult = {
  answer_id: 'answer-1',
  status: 'answered',
  answer: 'Le seuil est 15 [S2].',
  reason: null,
  citations: [{ citation_id: 'S2', filename: 'source.pdf', page: 4, extraction_method: 'indra_ocr',
    supporting_excerpt: 'La limite du protocole est 15.', truncated: false }],
  retrieval: { requested_mode: 'hybrid', effective_mode: 'bm25', fallback_reason: 'dense_unavailable' },
}

test('laboratory keeps synthetic artifacts distinct and shows measured runtime', async () => {
  workspaceFetch(async path => {
    if (path === '/api/health') return json({ status: 'ok', backend: 'local' })
    if (path === '/api/documents') return json({ documents: [] })
    if (path === '/api/laboratory/experiments') return json([{ id: 'retrieval-development', phase: '8',
      status: 'complete', evaluation_type: 'synthetic_document', rankings: { L0: { 'Recall@5': .5 } } }])
    if (path === '/api/laboratory/runtime') return json({ fastapi: 'healthy', storage: 'configured', backend: 'local',
      ollama: { status: 'unavailable', model: 'qwen2.5:3b' }, ocr: 'unknown', models: [],
      operations: { upload: { active: 0, samples: 1, p50_ms: 50, p95_ms: 50, outcomes: { ok: 1 } } } })
    throw new Error(path)
  })
  render(<MemoryRouter initialEntries={['/laboratoire']}><App /></MemoryRouter>)
  expect(await screen.findByText(/Documents synthétiques/, { selector: 'summary' })).toBeTruthy()
  expect(screen.getByRole('meter', { name: 'L0' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Observabilité' }))
  expect(await screen.findByText('Indisponible')).toBeTruthy()
  expect(screen.getByRole('rowheader', { name: 'upload' })).toBeTruthy()
})

test('laboratory does not render artifacts for a denied account', async () => {
  workspaceFetch(async path => path === '/api/laboratory/experiments'
    ? json({ detail: { code: 'research_access_denied' } }, 403)
    : json(path === '/api/documents' ? { documents: [] } : { status: 'ok', backend: 'local' }))
  render(<MemoryRouter initialEntries={['/laboratoire']}><App /></MemoryRouter>)
  expect(await screen.findByText('Ce compte n’a pas accès au laboratoire.')).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Comparaison' })).toBeNull()
})

test('conversation history loads a persisted answer and offers expansion', async () => {
  const conversation = { id: 'conversation-1', title: 'Étude privée', document_id: 'doc' }
  const detail = { ...conversation, messages: [
    { id: 'question-1', role: 'user', status: 'completed', text: 'Quel seuil ?' },
    { id: 'message-1', role: 'assistant', status: 'completed', result: answerFixture },
  ] }
  const fetcher = vi.fn(async (path: string) => {
    if (path === '/api/health') return json({ status: 'ok', backend: 'local' })
    if (path === '/api/documents') return json({ documents: [
      { document_id: 'doc', filename: 'source.pdf', chunks: 1 },
    ] })
    if (path === '/api/conversations') return json([conversation])
    if (path === '/api/conversations/conversation-1') return json(detail)
    if (path === '/api/conversations/conversation-1/messages/message-1/expand') return json({
      ...detail, messages: [...detail.messages, { id: 'note', role: 'assistant', status: 'completed',
        note: 'Les documents ne fournissent pas de passage supplémentaire.' }],
    }, 202)
    throw new Error(path)
  })
  workspaceFetch(fetcher)
  render(<MemoryRouter initialEntries={['/recherche']}><App /></MemoryRouter>)
  fireEvent.click(await screen.findByRole('button', { name: 'Assistant conversationnel' }))
  fireEvent.click(await screen.findByRole('button', { name: 'Étude privée' }))
  expect(await screen.findByText(/Le seuil est 15/)).toBeTruthy()
  expect(screen.getByRole('complementary', { name: 'Sources de la dernière réponse' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Développer la réponse' }))
  expect(await screen.findByText('Les documents ne fournissent pas de passage supplémentaire.')).toBeTruthy()
})

async function openAnswerWorkspace(reply: () => Promise<Response>) {
  const fetcher = vi.fn(async (path: string) => {
    if (path === '/api/health') return json({ status: 'ok', backend: 'local' })
    if (path === '/api/documents') return json({ documents: [{ document_id: 'doc', filename: 'source.pdf', chunks: 1 }] })
    expect(path).toBe('/api/answer')
    return reply()
  })
  workspaceFetch(fetcher)
  render(<MemoryRouter initialEntries={['/recherche']}><App /></MemoryRouter>)
  await screen.findByRole('option', { name: 'source.pdf' })
  fireEvent.change(screen.getByRole('combobox', { name: 'Action' }), { target: { value: 'answer' } })
  fireEvent.change(screen.getByRole('textbox', { name: 'Votre question' }), { target: { value: 'Quel seuil ?' } })
  return fetcher
}

test('answer submits scope and mode, shows loading, then opens a numbered cited excerpt', async () => {
  let finish!: (response: Response) => void
  const fetcher = await openAnswerWorkspace(() => new Promise(resolve => { finish = resolve }))
  fireEvent.change(screen.getByRole('combobox', { name: 'Document' }), { target: { value: 'doc' } })
  fireEvent.change(screen.getByRole('combobox', { name: 'Moteur de recherche' }), { target: { value: 'hybrid' } })
  fireEvent.click(screen.getByRole('button', { name: 'Générer une réponse' }))
  expect(screen.getByText('Génération de la réponse…')).toBeTruthy()
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith('/api/answer', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ question: 'Quel seuil ?', top_k: 10, mode: 'hybrid', document_id: 'doc' }),
  })))
  finish(json(answerFixture))
  expect(await screen.findByText(/Le seuil est 15/)).toBeTruthy()
  expect(screen.getByText(/Moteur demandé.*Hybride expérimental.*Moteur utilisé.*BM25/)).toBeTruthy()
  expect(screen.getByText(/Mode de secours utilisé.*Moteur vectoriel indisponible/)).toBeTruthy()
  expect(screen.getByText('Page 4 · OCR')).toBeTruthy()
  const excerpt = screen.getByText('La limite du protocole est 15.')
  expect(excerpt.closest('details')?.open).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: 'Ouvrir la source 1' }))
  expect(excerpt.closest('details')?.open).toBe(true)
})

test.each([
  ['insufficient_evidence', 200, 'Les passages consultés sont insuffisants.'],
  ['generation_unavailable', 503, 'Le modèle local est indisponible. La recherche de passages reste accessible.'],
] as const)('answer UI shows %s without showing citations', async (status, http, notice) => {
  await openAnswerWorkspace(async () => json({
    ...answerFixture, status, answer: null, citations: [],
    retrieval: { requested_mode: 'bm25', effective_mode: 'bm25', fallback_reason: null },
  }, http))
  fireEvent.click(screen.getByRole('button', { name: 'Générer une réponse' }))
  expect(await screen.findByText(notice)).toBeTruthy()
  expect(screen.queryByRole('button', { name: /Ouvrir la source/ })).toBeNull()
})

test('answer UI renders model text as text', async () => {
  await openAnswerWorkspace(async () => json({ ...answerFixture, answer: '<script>unsafe()</script> [S2]' }))
  fireEvent.click(screen.getByRole('button', { name: 'Générer une réponse' }))
  expect(await screen.findByText(/<script>unsafe/)).toBeTruthy()
  expect(document.querySelector('script')).toBeNull()
})

test('citation viewer requests the pinned generation, navigates pages and revokes private image URLs', async () => {
  const { SourceViewer } = await import('./components/source-viewer')
  const create = vi.fn(() => 'blob:private-frame')
  const revoke = vi.fn()
  vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: create, revokeObjectURL: revoke }))
  const fetcher = vi.fn(async () => new Response(new Blob(['preview'], { type: 'image/png' }), {
    headers: { 'Content-Type': 'image/png', 'X-Source-Page-Count': '3', 'X-Evidence-Highlight': 'chunk' },
  }))
  vi.stubGlobal('fetch', fetcher)
  bindWorkspace('workspace-a')
  const source = { ...answerFixture.citations[0], page: 2, document_id: 'doc', generation_id: 'original',
    chunk_id: 'doc:p2:c0' }
  const view = render(<SourceViewer source={source} onClose={vi.fn()} />)
  expect(await screen.findByAltText('Page physique 2')).toBeTruthy()
  expect(fetcher).toHaveBeenCalledWith('/api/documents/doc/generations/original/source/pages/2?chunk_id=doc%3Ap2%3Ac0',
    expect.objectContaining({ cache: 'no-store' }))
  expect(screen.getByText('Passage source surligné.')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Page suivante' }))
  expect(await screen.findByAltText('Page physique 3')).toBeTruthy()
  expect(fetcher).toHaveBeenLastCalledWith('/api/documents/doc/generations/original/source/pages/3', expect.anything())
  fireEvent.click(screen.getByRole('button', { name: 'Agrandir le zoom' }))
  expect(screen.getByText('125 %')).toBeTruthy()
  view.unmount()
  expect(revoke).toHaveBeenCalledTimes(2)
})

test('source viewer retains the supporting excerpt when the original is missing', async () => {
  const { SourceViewer } = await import('./components/source-viewer')
  vi.stubGlobal('fetch', vi.fn(async () => json({ detail: { code: 'original_source_unavailable' } }, 404)))
  render(<SourceViewer onClose={vi.fn()} source={{
    ...answerFixture.citations[0], document_id: 'legacy', generation_id: 'old',
  }} />)
  expect((await screen.findByRole('alert')).textContent).toContain('Document original indisponible.')
  expect(screen.getByText('La limite du protocole est 15.')).toBeTruthy()
})

test('late source response from a previous account cannot decode a private page', async () => {
  let finish!: (response: Response) => void
  vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>(resolve => { finish = resolve })))
  bindWorkspace('workspace-a')
  const pending = api.sourcePage({ ...answerFixture.citations[0], document_id: 'doc', generation_id: 'old' },
    2, new AbortController().signal)
  bindWorkspace('workspace-b')
  finish(new Response('private page', { headers: { 'Content-Type': 'image/png', 'X-Source-Page-Count': '3' } }))
  await expect(pending).rejects.toThrow('La session a changé.')
})

test('dashboard displays offline status without inventing inventory counts', async () => {
  workspaceFetch(vi.fn().mockRejectedValue(new TypeError('Offline')))
  render(<MemoryRouter><App /></MemoryRouter>)
  expect(await screen.findByText('API hors ligne')).toBeTruthy()
  expect(screen.getAllByText('—')).toHaveLength(4)
  expect(screen.getByRole('alert').textContent).toContain('indisponible')
  fireEvent.click(screen.getByRole('button', { name: 'Activer le thème clair' }))
  expect(document.documentElement.dataset.theme).toBe('light')
})

test('search sends configured parameters and retains cited passages after navigation', async () => {
  vi.stubGlobal('URL', Object.assign(class extends URL {}, {
    createObjectURL: () => 'blob:search-preview', revokeObjectURL: vi.fn(),
  }))
  const fetcher = vi.fn(async (url: string) => {
    if (url === '/api/health') return json({ status: 'ok', backend: 'local', model_checkpoint_exists: true })
    if (url === '/api/documents') return json({ documents: [] })
    if (url.startsWith('/api/documents/doc/generations/original/source/pages/4?')) {
      return new Response(new Blob(['preview'], { type: 'image/png' }), {
        headers: { 'Content-Type': 'image/png', 'X-Source-Page-Count': '5' },
      })
    }
    return json({ query: 'Calcul distribué', mode: 'bm25', results: [
      { rank: 1, page: 4, score: 1.25, filename: 'source.pdf', chunk_id: 'source:p4:c0', text: 'Passage du document.',
        document_id: 'doc', generation_id: 'original' },
    ] })
  })
  workspaceFetch(fetcher)
  render(<MemoryRouter initialEntries={['/recherche']}><App /></MemoryRouter>)
  await screen.findByText('API connectée')
  fireEvent.change(screen.getByRole('textbox', { name: 'Votre question' }), { target: { value: 'Calcul distribué' } })
  fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '3' } })
  fireEvent.click(screen.getByRole('button', { name: 'Rechercher' }))
  expect(await screen.findByText('source.pdf')).toBeTruthy()
  expect(fetcher).toHaveBeenCalledWith('/api/search', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ query: 'Calcul distribué', top_k: 3, mode: 'bm25' }),
  }))
  fireEvent.click(screen.getByRole('link', { name: 'Bibliothèque' }))
  fireEvent.click(screen.getByRole('link', { name: 'Recherche' }))
  expect(screen.getByText('Page 4 · Score 1,25')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Visualiser le document · Page 4' }))
  expect(await screen.findByAltText('Page physique 4')).toBeTruthy()
  expect(screen.getByRole('link', { name: 'Télécharger l’original' }).getAttribute('href'))
    .toBe('/api/documents/doc/generations/original/source')
  expect(sessionStorage.getItem('documind-research-v1')).toBeNull()
})

test('a dropped image uses OCR multipart upload and refreshes the library', async () => {
  const doc = { document_id: 'sample', filename: 'scan.png', chunks: 3 }
  let uploaded = false
  const fetcher = vi.fn(async (url: string, options?: RequestInit) => {
    if (url === '/api/health') return json({ status: 'ok', backend: 'local' })
    if (url === '/api/documents') return json({ documents: uploaded ? [doc] : [] })
    expect(url).toBe('/api/documents/upload-ocr')
    expect((options?.body as FormData).get('file')).toBeInstanceOf(File)
    uploaded = true
    return json({ ...doc, pages_with_text: 1, embedding_dimensions: 128, extraction_method: 'indra_ocr' })
  })
  workspaceFetch(fetcher)
  render(<MemoryRouter initialEntries={['/documents']}><App /></MemoryRouter>)
  fireEvent.drop(await screen.findByText('Glissez un fichier ici'), {
    dataTransfer: { files: [new File(['image'], 'scan.png', { type: 'image/png' })] },
  })
  fireEvent.click(screen.getByRole('button', { name: 'Indexer le document' }))
  await waitFor(() => expect(screen.getByRole('rowheader', { name: 'scan.png' })).toBeTruthy())
  expect(screen.getByText('Indra OCR · 1')).toBeTruthy()
})

test('backend diagnostics are not displayed', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(json({ detail: 'Internal connection information' }, 503)))
  await expect(api.documents()).rejects.toThrow('Le service est indisponible')
})

test('experimental hybrid is opt-in and shows effective lexical fallback', async () => {
  const fetcher = vi.fn(async (url: string) => {
    if (url === '/api/health') return json({ status: 'ok', backend: 'local' })
    if (url === '/api/documents') return json({ documents: [] })
    return json({ query: 'Calcul distribué', mode: 'bm25', requested_mode: 'hybrid',
      fallback_reason: 'no_compatible_active_vectors', results: [] })
  })
  workspaceFetch(fetcher)
  render(<MemoryRouter initialEntries={['/recherche']}><App /></MemoryRouter>)
  await screen.findByText('API connectée')
  const select = screen.getByRole<HTMLSelectElement>('combobox', { name: 'Moteur de recherche' })
  expect(select.value).toBe('bm25')
  fireEvent.change(select, { target: { value: 'hybrid' } })
  fireEvent.change(screen.getByRole('textbox', { name: 'Votre question' }), { target: { value: 'Calcul distribué' } })
  fireEvent.click(screen.getByRole('button', { name: 'Rechercher' }))
  expect(await screen.findByText(/Mode de secours utilisé/)).toBeTruthy()
  expect(screen.getByText(/BM25 · 0 résultat/)).toBeTruthy()
  expect(fetcher).toHaveBeenCalledWith('/api/search', expect.objectContaining({
    body: JSON.stringify({ query: 'Calcul distribué', top_k: 5, mode: 'hybrid' }),
  }))
})

test('protected route redirects and login establishes the workspace', async () => {
  const fetcher = vi.fn(async (url: string) => {
    if (url === '/api/auth/me') return json({ detail: { code: 'authentication_required' } }, 401)
    if (url === '/api/auth/csrf') return json({ csrf_token: 'csrf-fixture' })
    if (url === '/api/auth/login') return json(user)
    if (url === '/api/system/status') return json({ status: 'ok', backend: 'local' })
    return json({ documents: [] })
  })
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter initialEntries={['/documents']}><App /></MemoryRouter>)
  expect(await screen.findByRole('heading', { name: 'Connexion' })).toBeTruthy()
  expect(fetcher.mock.calls.map(([path]) => path)).not.toContain('/api/documents')
  fireEvent.change(screen.getByLabelText('Adresse e-mail'), { target: { value: user.email } })
  fireEvent.change(screen.getByLabelText('Mot de passe'), { target: { value: 'un mot de passe long' } })
  fireEvent.click(screen.getByRole('button', { name: 'Se connecter' }))
  expect(await screen.findByText('API connectée')).toBeTruthy()
  expect(fetcher.mock.calls.map(([path]) => path)).toContain('/api/documents')
})

test('registration shows password confirmation validation and submits with CSRF', async () => {
  const fetcher = vi.fn(async (url: string, options?: RequestInit) => {
    if (url === '/api/auth/me') return json({}, 401)
    if (url === '/api/auth/csrf') return json({ csrf_token: 'csrf-fixture' })
    if (url === '/api/auth/register') {
      expect(new Headers(options?.headers).get('X-CSRF-Token')).toBe('csrf-fixture')
      return json(user, 201)
    }
    if (url === '/api/system/status') return json({ status: 'ok', backend: 'local' })
    return json({ documents: [] })
  })
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter initialEntries={['/inscription']}><App /></MemoryRouter>)
  await screen.findByRole('heading', { name: 'Créer un compte' })
  fireEvent.change(screen.getByLabelText('Nom complet'), { target: { value: user.full_name } })
  fireEvent.change(screen.getByLabelText('Adresse e-mail'), { target: { value: user.email } })
  fireEvent.change(screen.getByLabelText('Mot de passe', { exact: true }), { target: { value: 'un mot de passe long' } })
  fireEvent.change(screen.getByLabelText('Confirmer le mot de passe'), { target: { value: 'incorrect' } })
  fireEvent.click(screen.getByRole('button', { name: 'Créer mon compte' }))
  expect(screen.getByRole('alert').textContent).toContain('15 caractères')
  fireEvent.change(screen.getByLabelText('Confirmer le mot de passe'), { target: { value: 'un mot de passe long' } })
  fireEvent.click(screen.getByRole('button', { name: 'Créer mon compte' }))
  expect(await screen.findByText('API connectée')).toBeTruthy()
})

test('logout discards a late search response before another login', async () => {
  let completeSearch: (response: Response) => void = () => undefined
  const b = { user_id: 'workspace-b', full_name: 'Karim Test', email: 'karim@example.test' }
  const requestedOwners: (string | null)[] = []
  vi.stubGlobal('fetch', (url: string, options?: RequestInit) => {
    if (url === '/api/auth/me') return Promise.resolve(json(user))
    if (url === '/api/auth/csrf') return Promise.resolve(json({ csrf_token: 'csrf-fixture' }))
    if (url === '/api/auth/logout') return Promise.resolve(new Response(null, { status: 204 }))
    if (url === '/api/auth/login') return Promise.resolve(json(b))
    if (url === '/api/system/status') return Promise.resolve(json({ status: 'ok', backend: 'local' }))
    if (url === '/api/documents') {
      requestedOwners.push(new Headers(options?.headers).get('X-Workspace-User'))
      return Promise.resolve(json({ documents: [] }))
    }
    return new Promise<Response>(resolve => { completeSearch = resolve })
  })
  render(<MemoryRouter initialEntries={['/recherche']}><App /></MemoryRouter>)
  await screen.findByText('API connectée')
  fireEvent.change(screen.getByLabelText('Votre question'), { target: { value: 'Ancienne requête' } })
  fireEvent.click(screen.getByRole('button', { name: 'Rechercher' }))
  await screen.findByText('Recherche des passages…')
  fireEvent.click(screen.getByLabelText('Compte'))
  fireEvent.click(screen.getByRole('button', { name: 'Se déconnecter' }))
  await screen.findByRole('heading', { name: 'Connexion' })
  fireEvent.change(screen.getByLabelText('Adresse e-mail'), { target: { value: b.email } })
  fireEvent.change(screen.getByLabelText('Mot de passe'), { target: { value: 'un mot de passe long' } })
  fireEvent.click(screen.getByRole('button', { name: 'Se connecter' }))
  await screen.findByText('API connectée')
  completeSearch(json({ mode: 'bm25', results: [
    { rank: 1, page: 1, score: 2, filename: 'secret-a.pdf', text: 'privé', chunk_id: 'a:1' },
  ] }))
  fireEvent.click(screen.getByRole('link', { name: 'Recherche' }))
  expect(await screen.findByText('Explorez vos documents')).toBeTruthy()
  expect(screen.queryByText('secret-a.pdf')).toBeNull()
  expect(requestedOwners).toEqual(['workspace-a', 'workspace-b'])
})

test('an unauthorized workspace API response returns to login', async () => {
  workspaceFetch(vi.fn(async (url: string) => url === '/api/health'
    ? json({ status: 'ok', backend: 'local' }) : json({ detail: { code: 'authentication_required' } }, 401)))
  render(<MemoryRouter><App /></MemoryRouter>)
  expect(await screen.findByRole('heading', { name: 'Connexion' })).toBeTruthy()
})

test('session configuration failure offers retry, then a 401 opens login', async () => {
  const fetcher = vi.fn()
    .mockResolvedValueOnce(json({ detail: { code: 'auth_configuration_unavailable' } }, 503))
    .mockResolvedValueOnce(json({ detail: { code: 'authentication_required' } }, 401))
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter initialEntries={['/documents']}><App /></MemoryRouter>)
  expect((await screen.findByRole('alert')).textContent).toContain('configuration')
  expect(screen.queryByRole('heading', { name: 'Connexion' })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Réessayer' }))
  expect(await screen.findByRole('heading', { name: 'Connexion' })).toBeTruthy()
  expect(fetcher.mock.calls.map(([url]) => url)).toEqual(['/api/auth/me', '/api/auth/me'])
})

test('a network outage during session restoration offers retry', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
  render(<MemoryRouter><App /></MemoryRouter>)
  expect(await screen.findByRole('button', { name: 'Réessayer' })).toBeTruthy()
  expect(screen.getByRole('alert').textContent).toContain('Connexion à FastAPI indisponible')
})
