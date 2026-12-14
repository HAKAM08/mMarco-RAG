export type Mode = 'bm25' | 'vector_atlas' | 'vector_local' | 'hybrid' | 'bm25_l1' | 'research_dense' | 'research_hybrid' | 'adaptive'
export type ResearchModel = 'v7-bigru' | 'v7-compact' | 'v6-full'
export type AnswerDetail = 'concise' | 'detailed' | 'comprehensive'
export interface ConversationMessage {
  id: string
  role: 'user' | 'assistant'
  status: string
  stage?: string
  text?: string
  note?: string
  result?: AnswerResult
  retrieval_query?: string
}
export interface Conversation {
  id: string
  title: string
  document_id: string | null
  messages?: ConversationMessage[]
}
export interface User { user_id: string; full_name: string; email: string }
export interface Health {
  status: string
  backend: string
  model_checkpoint_exists: boolean
}
export interface IndexedDocument {
  document_id: string
  filename: string
  chunks: number
  active_generation_id?: string | null
  processing?: DocumentProcessing
}
export interface DocumentProcessing {
  extraction_policy: string
  chunk_policy: string
  ocr_preprocessing: string
  pages: { page: number; classification: string; methods: string[]; warnings: string[] }[]
}
export interface UploadResult extends IndexedDocument {
  pages_with_text: number
  embedding_dimensions: number
  extraction_method?: 'indra_ocr'
}
export interface Passage {
  rank: number
  score: number
  filename: string
  page: number
  chunk_id: string
  text: string
  document_id?: string
  generation_id?: string | null
}
export interface SearchRequest { query: string; top_k: number; mode: Mode; document_id?: string }
export interface AnswerRequest { question: string; top_k: number; mode: Mode; document_id?: string; verify_support?: boolean }
export interface AnswerCitation {
  citation_id: string
  filename: string
  page: number
  supporting_excerpt: string
  extraction_method: string | null
  truncated: boolean
  document_id?: string
  generation_id?: string | null
  chunk_id?: string
}
export interface SourcePage { image: Blob; pages: number; highlighted: boolean }
export interface AnswerResult {
  answer_id: string
  answer: string | null
  status: 'answered' | 'insufficient_evidence' | 'no_eligible_documents' |
    'generation_unavailable' | 'generation_failed' | 'invalid_generated_response'
  reason: string | null
  citations: AnswerCitation[]
  claims?: { claim_id: string; text: string; evidence_ids: string[]; verification: string; findings: string[] }[]
  partial?: boolean
  conflict?: boolean
  retrieval: { requested_mode: Mode; effective_mode: Mode; fallback_reason: string | null;
    routing?: { selected_model: ResearchModel | null; reasons: string[] } | null }
}
export interface SearchResult { mode: Mode; query: string; results: Passage[]; requested_mode?: Mode; fallback_reason?: string }
export interface OcrPreview {
  filename: string
  pages_with_text: number
  preview_pages: { page: number; text: string; ocr_source: string }[]
}

const descriptions: Record<number, string> = {
  400: 'Le serveur a refusé la demande. Vérifiez le fichier ou les paramètres.',
  404: 'Cette fonction est indisponible sur le serveur connecté.',
  413: 'Le fichier dépasse la limite de 12 Mo.',
  429: 'Trop de tentatives. Réessayez dans un instant.',
  422: 'Vérifiez les champs et réessayez.',
}

const authMessages: Record<string, string> = {
  invalid_credentials: 'Adresse e-mail ou mot de passe incorrect.',
  auth_configuration_unavailable: 'La configuration du serveur d’authentification est incomplète.',
  authentication_required: 'Votre session a expiré. Reconnectez-vous.',
  invalid_auth_input: 'Vérifiez les champs du formulaire.',
  registration_unavailable: 'Ce compte ne peut pas être créé avec cette adresse.',
  workspace_session_changed: 'Votre session a changé. Reconnectez-vous.',
  document_revision_conflict: 'Le document a été modifié. Réessayez.',
  csrf_rejected: 'La demande a expiré. Réessayez.',
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

let workspaceUser: string | null = null
let epoch = 0
export function bindWorkspace(user: string | null) {
  workspaceUser = user
  epoch += 1
}

async function csrfToken() {
  const response = await fetch('/api/auth/csrf', { cache: 'no-store', credentials: 'same-origin',
    signal: AbortSignal.timeout(10000) })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw apiFailure(response.status, body?.detail)
  }
  const { csrf_token } = await response.json() as { csrf_token: string }
  return csrf_token
}

const safeDetails: Record<string, string> = {
  'Only PDF files are supported': 'Sélectionnez un fichier PDF.',
  'No extractable text found. Scanned PDFs need OCR (not included yet).': 'Aucun texte extractible. Choisissez la méthode PDF numérisé.',
  'No readable text found in the image or scanned PDF': 'Aucun texte lisible. Essayez une image plus nette.',
  'File content is not a readable image': 'Le contenu du fichier ne correspond pas à une image lisible.',
  'Password-protected PDFs are not supported': 'Les PDF protégés par mot de passe ne sont pas pris en charge.',
  'vector_atlas requires AGENT_BACKEND=mongodb and an Atlas vector index': 'La recherche Atlas nécessite MongoDB et un index vectoriel côté serveur.',
}

function apiFailure(status: number, detail: unknown) {
  if (typeof detail === 'string' && Object.hasOwn(safeDetails, detail)) {
    return new ApiError(safeDetails[detail], status)
  }
  const code = detail && typeof detail === 'object' && 'code' in detail ? detail.code : undefined
  const message = typeof code === 'string' && Object.hasOwn(authMessages, code) ? authMessages[code] : undefined
  return new ApiError(message ?? descriptions[status]
    ?? 'Le service est indisponible. Consultez l’état du système.', status)
}

async function request<T>(path: string, init?: RequestInit, decode?: (response: Response) => Promise<T>, timeoutMs?: number): Promise<T> {
  const isRead = !init?.method
  const isPrivate = !path.startsWith('/auth/') || path === '/auth/logout'
  const requestEpoch = epoch
  const owner = workspaceUser
  const timeout = AbortSignal.timeout(timeoutMs ?? (isRead ? 10000 : 300000))
  const signal = init?.signal ? AbortSignal.any([timeout, init.signal]) : timeout
  try {
    const headers = new Headers(init?.headers)
    if (!isRead) headers.set('X-CSRF-Token', await csrfToken())
    if (isPrivate && owner) headers.set('X-Workspace-User', owner)
    if (requestEpoch !== epoch) throw new ApiError('La session a changé.', 401)
    const response = await fetch('/api' + path, { ...init, headers, signal,
      credentials: 'same-origin', cache: 'no-store' })
    if (requestEpoch !== epoch) throw new ApiError('La session a changé.', 401)
    if (!response.ok) {
      const detail = await response.json().catch(() => null)
      if (requestEpoch !== epoch) throw new ApiError('La session a changé.', 401)
      // Backend diagnostics can contain connection details and filesystem paths.
      if (response.status === 401 && isPrivate && owner && requestEpoch === epoch) {
        window.dispatchEvent(new Event('documind-session-expired'))
      }
      if (path === '/answer' && [502, 503, 504].includes(response.status) &&
          typeof detail?.answer_id === 'string' && Array.isArray(detail.citations) && detail.retrieval) {
        return detail as T
      }
      throw apiFailure(response.status, detail?.detail)
    }
    if (response.status === 204) return undefined as T
    if (!decode && !response.headers.get('content-type')?.includes('application/json')) {
      throw new Error('Le serveur a renvoyé une réponse inattendue.')
    }
    const data = decode ? await decode(response) : await response.json() as T
    if (requestEpoch !== epoch) throw new ApiError('La session a changé.', 401)
    return data
  } catch (error) {
    if (timeout.aborted) throw new Error('Le délai de réponse est dépassé.')
    if (error instanceof TypeError) throw new Error('Connexion à FastAPI indisponible.')
    throw error
  }
}

function sendFile<T>(path: string, file: File) {
  const body = new FormData()
  body.append('file', file)
  return request<T>(path, { method: 'POST', body })
}

function sendJson<T>(path: string, body: unknown, method = 'POST') {
  return request<T>(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
}

export type MetricRow = Record<string, number>
export interface Experiment {
  id: string; phase: string; evaluation_type: string; status: string; reason?: string; artifact_sha256?: string
  identity?: Record<string, string>; training_pool?: string
  models?: { label: string; architecture: string | null; seed: number | null; parameters: number | null;
    dimensions: number | null; cap: number | null; passages_per_second: number | null;
    query_median_ms: number | null; checkpoint_sha256: string | null; embedding_space_id: string | null;
    tokenizer_sha256: string | null; checkpoint_bytes: number | null; training_steps: number | null; unique_examples: number | null;
    status: string; metrics: MetricRow }[]
  rankings?: Record<string, MetricRow>
  seed_averages?: Record<string, MetricRow>
  controlled?: Record<string, MetricRow>
  designs?: Record<string, MetricRow>
  ocr?: (MetricRow & { preset: string })[]
  checks_passed?: number
  checks_total?: number
}
export type LabPassage = AnswerCitation & { rank: number; score: number; branch?: unknown }
export interface DiscussionComparison {
  document_id: string; generation_id: string; total_chunks: number; snapshot_ms: number; compatible_chunks: Record<string, number>
  results: { strategy: string; effective_mode: string | null; encoder?: string; milliseconds?: number;
    fallback?: string; passages: LabPassage[]; metrics?: MetricRow }[]
}
export interface EvidenceAnchor {
  document_id: string; generation_id: string; chunk_id: string; page: number; group: string; excerpt: string
}
export interface ReviewDraft {
  question: string; criteria: string; category: string; answerable: boolean; evidence: EvidenceAnchor[]
  document_scope?: { document_id: string; generation_id: string }[]
}
export interface ReviewCollection {
  id: string; title: string; split: 'development' | 'final'; status: string; version: number; dataset_sha256?: string
  cases: { id: string; draft: ReviewDraft; reviews: { decision: string; adjudicated: boolean; confidence: number; correction?: ReviewDraft }[] }[]
}
export interface LabRuntime {
  fastapi: string; storage: string; backend: string; ollama: { status: string; model: string }; ocr: string
  models: { id: string; available: boolean }[]
  operations: Record<string, { active: number; samples: number; p50_ms: number | null; p95_ms: number | null; outcomes: Record<string, number> }>
}

export const api = {
  experiments: () => request<Experiment[]>('/laboratory/experiments', undefined, undefined, 30000),
  labRuntime: () => request<LabRuntime>('/laboratory/runtime'),
  labCompare: (body: { question: string; document_id: string; depth: number; collection_id?: string; case_id?: string }) =>
    sendJson<DiscussionComparison>('/laboratory/compare', body),
  labCollections: () => request<ReviewCollection[]>('/laboratory/collections'),
  labCreate: (body: { title: string; split: 'development' | 'final'; supersedes?: string }) =>
    sendJson<ReviewCollection>('/laboratory/collections', body),
  labAdd: (id: string, draft: ReviewDraft) => sendJson<unknown>(`/laboratory/collections/${id}/cases`, draft),
  labReview: (id: string, caseId: string, body: { decision: string; confidence: number; note: string; adjudicated: boolean; correction?: ReviewDraft }) =>
    sendJson<unknown>(`/laboratory/collections/${id}/cases/${caseId}/reviews`, body),
  labFreeze: (id: string, protocol: string) => sendJson<ReviewCollection>(`/laboratory/collections/${id}/freeze`, { protocol }),
  labOcr: (passage: LabPassage, reference: string) => sendJson<{ normalization: string; results: {
    method: string; status: string; text?: string; cer?: number; wer?: number;
    milliseconds?: number; numerical_token_recall?: number | null; accent_character_recall?: number | null; page_covered?: boolean
  }[] }>('/laboratory/ocr', { document_id: passage.document_id, generation_id: passage.generation_id,
    page: passage.page, reference, independent_reference: true }),
  conversations: () => request<Conversation[]>('/conversations'),
  conversation: (id: string, signal?: AbortSignal) => request<Conversation>(`/conversations/${id}`, { signal }),
  createConversation: (title: string) => sendJson<Conversation>('/conversations', { title }),
  renameConversation: (id: string, title: string) => sendJson<Conversation>(`/conversations/${id}`, { title }, 'PATCH'),
  deleteConversation: (id: string) => request<{ deleted: boolean }>(`/conversations/${id}`, { method: 'DELETE' }),
  sendMessage: (id: string, body: AnswerRequest & { detail: AnswerDetail; model: ResearchModel; recover_evidence: boolean; reformulate: boolean }) =>
    sendJson<Conversation>(`/conversations/${id}/messages`, { ...body, submission_id: globalThis.crypto.randomUUID() }),
  messageAction: (id: string, message: string, action: 'regenerate' | 'expand' | 'cancel') =>
    sendJson<Conversation>(`/conversations/${id}/messages/${message}/${action}`, { submission_id: globalThis.crypto.randomUUID() }),
  retrievalModels: () => request<{ id: string; available: boolean }[]>('/retrieval/models'),
  embeddings: (id: string) =>
    request<{ models: Record<ResearchModel, { status: string; completed_chunks?: number; expected_chunks?: number }> }>(
      `/documents/${encodeURIComponent(id)}/embeddings/status`),
  reindex: (id: string, model: ResearchModel, action: 'reindex' | 'cancel') =>
    sendJson<unknown>(`/documents/${encodeURIComponent(id)}/embeddings/${action}`, { model }),
  health: () => request<Health>('/system/status'),
  me: () => request<User>('/auth/me'),
  login: (email: string, password: string) => request<User>('/auth/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }),
  }),
  register: (full_name: string, email: string, password: string) => request<User>('/auth/register', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ full_name, email, password }),
  }),
  logout: () => request<void>('/auth/logout', { method: 'POST' }),
  documents: () => request<{ documents: IndexedDocument[] }>('/documents'),
  upload: (file: File, ocr: boolean) => sendFile<UploadResult>(ocr ? '/documents/upload-ocr' : '/documents/upload', file),
  uploadIntelligent: (file: File, contrast: boolean) =>
    sendFile<UploadResult>(`/documents/upload-intelligent?preset=${contrast ? 'contrast' : 'none'}`, file),
  preview: (file: File) => sendFile<OcrPreview>('/ocr/preview', file),
  sourcePage: (source: AnswerCitation, page: number, signal: AbortSignal) => {
    const document = encodeURIComponent(source.document_id ?? '')
    const generation = encodeURIComponent(source.generation_id ?? '')
    let evidence = page === source.page && source.chunk_id ? '?chunk_id=' + encodeURIComponent(source.chunk_id) : ''
    if (evidence && source.truncated) evidence += '&excerpt_chars=' + Array.from(source.supporting_excerpt).length
    return request<SourcePage>(`/documents/${document}/generations/${generation}/source/pages/${page}${evidence}`,
      { signal }, async response => {
        const pages = Number(response.headers.get('X-Source-Page-Count'))
        if (response.headers.get('Content-Type') !== 'image/png' || !Number.isInteger(pages) || pages < page) {
          throw new Error('Le serveur a renvoyé une page inattendue.')
        }
        return { image: await response.blob(), pages,
          highlighted: response.headers.get('X-Evidence-Highlight') === 'chunk' }
      })
  },
  answer: (question: AnswerRequest) => request<AnswerResult>('/answer', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(question),
  }),
  search: (query: SearchRequest) => request<SearchResult>('/search', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(query),
  }),
}

export const fileExtension = (filename: string) => filename.split('.').pop()?.toLowerCase() ?? ''
export function validateFile(file: File) {
  if (!['pdf', 'png', 'jpg', 'jpeg'].includes(fileExtension(file.name))) return 'Formats acceptés : PDF, PNG et JPG.'
  if (!file.size) return 'Le fichier est vide.'
  if (file.size > 12 * 1024 * 1024) return 'Le fichier dépasse la limite de 12 Mo.'
  return ''
}

export const errorMessage = (error: unknown) => error instanceof Error ? error.message : 'Une erreur est survenue.'
