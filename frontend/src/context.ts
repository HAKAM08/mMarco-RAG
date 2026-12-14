import { createContext, useContext } from 'react'
import type { Health, IndexedDocument, UploadResult } from './api'

export type Remote<T> = { data: T | null; loading: boolean; error: string }
export const WorkspaceContext = createContext<{
  health: Remote<Health>
  documents: Remote<IndexedDocument[]>
  refresh: () => void
  addUpload: (result: UploadResult) => void
  uploads: Record<string, UploadResult>
} | null>(null)

export function useWorkspace() {
  const workspace = useContext(WorkspaceContext)
  if (!workspace) throw new Error('Workspace provider missing')
  return workspace
}
