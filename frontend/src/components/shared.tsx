import { useId, useRef, type ReactNode } from 'react'
import { AlertCircle, ChevronDown, LoaderCircle, UploadCloud, type LucideIcon } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { Button } from './ui/button'

export function Page({ title, description, actions, children }: {
  title: string; description: string; actions?: ReactNode; children: ReactNode
}) {
  const reduce = useReducedMotion()
  return <motion.div className="page" initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .2 }}>
    <div className="page-heading">
      <div><h1>{title}</h1><p>{description}</p></div>{actions}
    </div>
    {children}
  </motion.div>
}

export function Empty({ icon: Icon, title, description, action }: {
  icon: LucideIcon; title: string; description: string; action?: ReactNode
}) {
  return <div className="empty"><span className="icon-box"><Icon size={23} /></span><h3>{title}</h3><p>{description}</p>{action}</div>
}

export function ErrorNotice({ message }: { message: string }) {
  return <div className="error-notice" role="alert"><AlertCircle size={18} /><span>{message}</span></div>
}

export function Skeleton({ label = 'Chargement…' }: { label?: string }) {
  return <div role="status" className="skeleton"><span className="sr-only">{label}</span></div>
}

export function Spinner() { return <LoaderCircle size={17} className="spinner" aria-hidden="true" /> }

export function Select({ label, value, onChange, children }: {
  label: string; value: string; onChange: (value: string) => void; children: ReactNode
}) {
  return <label className="field"><span>{label}</span><span className="select-wrap">
    <select value={value} onChange={event => onChange(event.target.value)}>{children}</select>
    <ChevronDown size={15} aria-hidden="true" />
  </span></label>
}

export function Dropzone({ onFile, disabled }: { onFile: (file: File) => void; disabled: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  const id = useId()
  return <div className="dropzone"
    onDragOver={event => { event.preventDefault(); event.dataTransfer.dropEffect = disabled ? 'none' : 'copy' }}
    onDrop={event => { event.preventDefault(); const file = event.dataTransfer.files[0]; if (!disabled && file) onFile(file) }}>
    <span className="icon-box"><UploadCloud size={23} /></span>
    <div><strong>Glissez un fichier ici</strong><p id={id}>PDF, PNG ou JPG · 12 Mo maximum · un fichier à la fois</p></div>
    <input ref={input} type="file" hidden accept=".pdf,.png,.jpg,.jpeg" disabled={disabled}
      onChange={event => { const file = event.target.files?.[0]; if (file) onFile(file); event.target.value = '' }} />
    <Button type="button" variant="outline" disabled={disabled} aria-describedby={id} onClick={() => input.current?.click()}>Choisir un fichier</Button>
  </div>
}
