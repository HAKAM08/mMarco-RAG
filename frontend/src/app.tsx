import { useCallback, useEffect, useRef, useState } from 'react'
import { Activity, BookOpen, FileScan, LayoutGrid, Moon, Search, Settings, Sun } from 'lucide-react'
import { NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { Toaster } from 'sonner'
import { ApiError, api, bindWorkspace, errorMessage, type Health, type IndexedDocument, type UploadResult, type User } from './api'
import { WorkspaceContext, type Remote } from './context'
import { Button } from './components/ui/button'
import { Dashboard } from './pages/dashboard'
import { Library } from './pages/library'
import { Research } from './pages/research'
import { Ocr } from './pages/ocr'
import { System } from './pages/system'
import { AuthenticationForm } from './pages/authentication'
import { Laboratory } from './pages/laboratory'

const navigation = [
  { path: '/', label: 'Vue d’ensemble', icon: LayoutGrid },
  { path: '/documents', label: 'Bibliothèque', icon: BookOpen },
  { path: '/recherche', label: 'Recherche', icon: Search },
  { path: '/ocr', label: 'Studio OCR', icon: FileScan },
  { path: '/laboratoire', label: 'Laboratoire IA', icon: Activity },
  { path: '/systeme', label: 'État du système', icon: Settings },
]

function useRemote<T>(load: () => Promise<T>, generation: number) {
  const [result, setResult] = useState<Remote<T>>({ data: null, loading: true, error: '' })
  useEffect(() => {
    let active = true
    load().then(data => { if (active) setResult({ data, loading: false, error: '' }) })
      .catch(error => { if (active) setResult({ data: null, loading: false, error: errorMessage(error) }) })
    return () => { active = false }
  }, [load, generation])
  return [result, setResult] as const
}

const loadDocuments = () => api.documents().then(response => response.documents)

export function App() {
  const [user, setUser] = useState<User | null>(null)
  const [checking, setChecking] = useState(true)
  const [sessionError, setSessionError] = useState('')
  const requestNumber = useRef(0)
  const channel = useRef<BroadcastChannel | null>(null)
  const current = useRef<User | null>(null)
  const { pathname } = useLocation()

  const changeSession = useCallback((next: User | null) => {
    requestNumber.current += 1
    bindWorkspace(next?.user_id ?? null)
    current.current = next
    setUser(next)
    setChecking(false)
  }, [])

  const restore = useCallback((hide: boolean) => {
    if (hide) {
      changeSession(null)
      setChecking(true)
    }
    const request = ++requestNumber.current
    setSessionError('')
    void api.me().then(next => {
      if (request !== requestNumber.current) return
      if (current.current?.user_id !== next.user_id) changeSession(next)
      else setChecking(false)
    }).catch(failure => {
      if (request !== requestNumber.current) return
      changeSession(null)
      if (!(failure instanceof ApiError && failure.status === 401)) {
        setSessionError(errorMessage(failure))
      }
    })
  }, [changeSession])

  useEffect(() => {
    try { sessionStorage.removeItem('documind-research-v1') } catch { /* Browser storage is optional. */ }
    const expired = () => changeSession(null)
    const focused = () => { if (current.current) restore(false) }
    window.addEventListener('documind-session-expired', expired)
    window.addEventListener('focus', focused)
    if (typeof BroadcastChannel !== 'undefined') {
      channel.current = new BroadcastChannel('documind-session')
      channel.current.onmessage = () => restore(true)
    }
    restore(true)
    return () => {
      requestNumber.current += 1
      window.removeEventListener('documind-session-expired', expired)
      window.removeEventListener('focus', focused)
      channel.current?.close()
      channel.current = null
    }
  }, [changeSession, restore])

  if (checking) return <main className="auth-shell"><p role="status">Vérification de la session…</p></main>
  if (sessionError) return <main className="auth-shell">
    <section className="card auth-card" aria-labelledby="session-heading">
      <h1 id="session-heading">Authentification indisponible</h1>
      <p role="alert">{sessionError}</p>
      <Button onClick={() => restore(true)}>Réessayer</Button>
    </section>
  </main>
  const authPath = pathname === '/connexion' || pathname === '/inscription'
  if (!user) return authPath
    ? <AuthenticationForm key={pathname} registration={pathname === '/inscription'}
        onAuthenticated={next => { changeSession(next); channel.current?.postMessage('changed') }} />
    : <Navigate replace to="/connexion" />
  if (authPath) return <Navigate replace to="/" />
  return <Workspace key={user.user_id} user={user} onLogout={async () => {
    await api.logout()
    changeSession(null)
    channel.current?.postMessage('changed')
  }} />
}

function Workspace({ user, onLogout }: { user: User; onLogout: () => Promise<void> }) {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try { return localStorage.getItem('documind-theme') === 'light' ? 'light' : 'dark' }
    catch { return 'dark' }
  })
  const [generation, setGeneration] = useState(0)
  const [health, setHealth] = useRemote<Health>(api.health, generation)
  const [documents, setDocuments] = useRemote<IndexedDocument[]>(loadDocuments, generation)
  const [uploads, setUploads] = useState<Record<string, UploadResult>>({})
  const [logoutError, setLogoutError] = useState('')
  const [loggingOut, setLoggingOut] = useState(false)
  const refresh = useCallback(() => {
    setHealth(previous => ({ ...previous, loading: true, error: '' }))
    setDocuments(previous => ({ ...previous, loading: true, error: '' }))
    setGeneration(value => value + 1)
  }, [setHealth, setDocuments])
  const addUpload = (result: UploadResult) => {
    setUploads(previous => ({ ...previous, [result.document_id]: result }))
    refresh()
  }
  const { pathname } = useLocation()
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('documind-theme', theme) } catch { /* Storage is optional. */ }
  }, [theme])
  useEffect(() => {
    document.title = (navigation.find(item => item.path === pathname)?.label ?? 'Accueil') + ' — DocuMind AI'
    window.scrollTo(0, 0)
  }, [pathname])

  const online = health.data?.status === 'ok'
  const status = health.loading ? 'Connexion…' : online ? 'API connectée' : 'API hors ligne'

  return <WorkspaceContext.Provider value={{ health, documents, uploads, refresh, addUpload }}>
    <a href="#main" className="skip-link">Aller au contenu</a>
    <div className="shell">
      <aside className="sidebar">
        <NavLink to="/" className="brand"><span className="brand-mark"><BookOpen size={20} /></span><span>DocuMind <b>AI</b></span></NavLink>
        <nav aria-label="Navigation principale">
          {navigation.map(({ path, label, icon: Icon }) => <NavLink end to={path} key={path} className="nav-link">
            <Icon size={18} aria-hidden="true" /><span>{label}</span>
          </NavLink>)}
        </nav>
        <div className="sidebar-footer"><span className="icon-box"><Activity size={16} /></span><div><strong>Espace académique</strong><small>Recherche documentaire</small></div></div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <span className="breadcrumb">Espace de travail <span>/</span> <strong>{navigation.find(item => item.path === pathname)?.label}</strong></span>
          <div className="topbar-actions">
            <NavLink to="/systeme" className="status" data-online={online} aria-live="polite"><i />{status}</NavLink>
            <Button variant="outline" className="icon-button" aria-label={theme === 'dark' ? 'Activer le thème clair' : 'Activer le thème sombre'}
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>{theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}</Button>
            <details className="account-menu">
              <summary aria-label="Compte">{user.full_name.split(' ').slice(0, 2).map(part => part[0]).join('').toUpperCase()}</summary>
              <div className="card account-panel">
                <strong>{user.full_name}</strong><small>{user.email}</small>
                <Button variant="outline" disabled={loggingOut} onClick={() => {
                  setLoggingOut(true)
                  setLogoutError('')
                  void onLogout().catch(failure => setLogoutError(errorMessage(failure)))
                    .finally(() => setLoggingOut(false))
                }}>Se déconnecter</Button>
                {logoutError && <p role="alert">{logoutError}</p>}
              </div>
            </details>
          </div>
        </header>
        <main id="main" tabIndex={-1}>
          <section hidden={pathname !== '/recherche'} aria-label="Espace de recherche"><Research /></section>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/documents" element={<Library />} />
            <Route path="/recherche" element={null} />
            <Route path="/ocr" element={<Ocr />} />
            <Route path="/laboratoire" element={<Laboratory />} />
            <Route path="/systeme" element={<System />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </div>
    <Toaster theme={theme} position="bottom-right" richColors closeButton />
  </WorkspaceContext.Provider>
}
