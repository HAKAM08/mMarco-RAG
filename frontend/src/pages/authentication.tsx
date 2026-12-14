import { useState, type FormEvent } from 'react'
import { BookOpen } from 'lucide-react'
import { Link } from 'react-router-dom'
import { api, errorMessage, type User } from '../api'
import { Button } from '../components/ui/button'

export function AuthenticationForm({ registration, onAuthenticated }: {
  registration: boolean; onAuthenticated: (user: User) => void
}) {
  const [fullName, setFullName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [show, setShow] = useState(false)
  const [pending, setPending] = useState(false)
  const [problem, setProblem] = useState('')
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending) return
    if (Array.from(password).length > 256) {
      setProblem('Le mot de passe est limité à 256 caractères.')
      return
    }
    if (registration && (Array.from(password).length < 15 || password !== confirm)) {
      setProblem('Utilisez au moins 15 caractères et confirmez le même mot de passe.')
      return
    }
    setProblem('')
    setPending(true)
    try {
      onAuthenticated(await (registration ? api.register(fullName, email, password) : api.login(email, password)))
    } catch (failure) {
      setProblem(errorMessage(failure))
    } finally { setPending(false) }
  }
  return <main className="auth-shell">
    <section className="card auth-card" aria-labelledby="auth-heading">
      <div className="brand"><span className="brand-mark"><BookOpen size={20} /></span><span>DocuMind <b>AI</b></span></div>
      <h1 id="auth-heading">{registration ? 'Créer un compte' : 'Connexion'}</h1>
      <p className="hint">Accédez à votre espace documentaire privé.</p>
      <form className="auth-form" onSubmit={event => { void submit(event) }} aria-busy={pending}>
        {registration && <label className="field"><span>Nom complet</span>
          <input autoComplete="name" required minLength={2} maxLength={100} value={fullName} onChange={e => setFullName(e.target.value)} />
        </label>}
        <label className="field"><span>Adresse e-mail</span>
          <input type="email" autoComplete="username" required maxLength={254} value={email} onChange={e => setEmail(e.target.value)} />
        </label>
        <label className="field"><span>Mot de passe</span>
          <input type={show ? 'text' : 'password'} autoComplete={registration ? 'new-password' : 'current-password'}
            required value={password} onChange={e => setPassword(e.target.value)}
            aria-describedby={registration ? 'password-help' : undefined} />
        </label>
        {registration && <>
          <small id="password-help" className="hint">De 15 à 256 caractères.</small>
          <label className="field"><span>Confirmer le mot de passe</span>
            <input type={show ? 'text' : 'password'} autoComplete="new-password" required value={confirm} onChange={e => setConfirm(e.target.value)} />
          </label>
        </>}
        <label className="auth-toggle"><input type="checkbox" checked={show} onChange={e => setShow(e.target.checked)} /> Afficher le mot de passe</label>
        {problem && <p role="alert" className="hint">{problem}</p>}
        <Button type="submit" disabled={pending}>{pending ? 'Veuillez patienter…' : registration ? 'Créer mon compte' : 'Se connecter'}</Button>
      </form>
      <Link to={registration ? '/connexion' : '/inscription'}>{registration ? 'Déjà un compte ? Se connecter' : 'Créer un compte'}</Link>
    </section>
  </main>
}
