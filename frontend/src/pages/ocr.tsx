import { useEffect, useState } from 'react'
import { FileScan, FileText, ScanText, Upload } from 'lucide-react'
import { toast } from 'sonner'
import { api, errorMessage, fileExtension, validateFile, type OcrPreview } from '../api'
import { useWorkspace } from '../context'
import { Dropzone, Empty, ErrorNotice, Page, Spinner } from '../components/shared'
import { Button } from '../components/ui/button'

export function Ocr() {
  const { addUpload } = useWorkspace()
  const [file, setFile] = useState<File>()
  const [imageUrl, setImageUrl] = useState('')
  const [preview, setPreview] = useState<OcrPreview>()
  const [pending, setPending] = useState<'preview' | 'index'>()
  const [indexed, setIndexed] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!file || fileExtension(file.name) === 'pdf') { setImageUrl(''); return }
    const url = URL.createObjectURL(file)
    setImageUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function selectFile(selected: File) {
    const invalid = validateFile(selected)
    setError(invalid)
    setFile(invalid ? undefined : selected)
    setPreview(undefined)
    setIndexed(false)
  }
  async function run(action: 'preview' | 'index') {
    if (!file || pending) return
    setPending(action)
    setError('')
    try {
      if (action === 'preview') setPreview(await api.preview(file))
      else {
        const result = await api.upload(file, true)
        addUpload(result)
        setIndexed(true)
        toast.success('Document OCR indexé', { description: result.filename })
      }
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setPending(undefined) }
  }

  return <Page title="Studio OCR" description="Extrayez le texte d’une photo ou d’un PDF numérisé avec Indra OCR.">
    <div className="split">
      <section className="card section-card">
        <div className="section-heading"><div><h2>Document source</h2><p>L’aperçu OCR ne modifie pas la bibliothèque.</p></div></div>
        <Dropzone onFile={selectFile} disabled={Boolean(pending)} />
        {file && <><div className="selected"><FileText size={18} /><strong>{file.name}</strong><small>{Math.ceil(file.size / 1024)} Ko</small></div>
          {imageUrl && <img className="image-preview" src={imageUrl} alt="Aperçu du document sélectionné" />}
          <Button disabled={Boolean(pending)} onClick={() => void run('preview')}>{pending === 'preview' ? <Spinner /> : <ScanText size={17} />}{pending === 'preview' ? 'Reconnaissance en cours…' : 'Reconnaître le texte'}</Button></>}
        {error && <ErrorNotice message={error} />}
      </section>
      <section className="card section-card">
        <div className="section-heading"><div><h2>Texte reconnu</h2><p>Aperçu limité à 5 pages et 2 000 caractères par page.</p></div></div>
        {preview ? <>
          <p className="hint">{preview.filename} · {preview.pages_with_text} page(s) avec du texte</p>
          {preview.preview_pages.map(page => <article className="ocr-page" key={page.page}><h3>Page {page.page} <small>Source {page.ocr_source}</small></h3><p className="excerpt">{page.text}</p></article>)}
          <Button disabled={!preview.pages_with_text || Boolean(pending) || indexed} onClick={() => void run('index')}>{pending === 'index' ? <Spinner /> : <Upload size={17} />}{indexed ? 'Document indexé' : pending === 'index' ? 'Indexation en cours…' : 'Indexer le document'}</Button>
        </> : <Empty icon={FileScan} title="Aucun texte affiché" description="Sélectionnez un fichier et lancez la reconnaissance." />}
      </section>
    </div>
  </Page>
}
