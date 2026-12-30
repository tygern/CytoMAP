import { useEffect, useState } from 'react'
import {
  ApiError, describeError, listFolder, type FileEntry, type FolderListing,
} from './api'
import { Modal } from './Modal'

const LAST_FOLDER = 'cytomap:last-folder'
const LABELS = { folder: 'Folder', csv: 'CSV', flowjo: 'FlowJo', workspace: 'CytoMAP' }

interface Props {
  mode: 'open' | 'save'
  initialName?: string
  onClose: () => void
  /** Resolves once the file is dealt with; a rejection is shown to the user. */
  onOpen?: (entry: FileEntry) => Promise<void>
  onSave?: (folder: string, name: string, overwrite: boolean) => Promise<void>
}

export function FileBrowser({ mode, initialName = '', onClose, onOpen, onSave }: Props) {
  const [path, setPath] = useState<string | undefined>(
    () => localStorage.getItem(LAST_FOLDER) ?? undefined,
  )
  const [listing, setListing] = useState<FolderListing | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [name, setName] = useState(initialName)

  useEffect(() => {
    const abort = new AbortController()
    listFolder(path, abort.signal).then(
      (found) => {
        setListing(found)
        localStorage.setItem(LAST_FOLDER, found.path)
      },
      (reason) => {
        if (abort.signal.aborted) return
        // The remembered folder may have been deleted or be on an unplugged drive.
        if (path && !listing) setPath(undefined)
        else setError(describeError(reason))
      },
    )
    return () => abort.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path])

  const run = async (action: () => Promise<void>) => {
    setBusy(true)
    setError(null)
    try {
      await action()
    } catch (reason) {
      setError(describeError(reason))
      setBusy(false)
    }
  }

  const save = () => run(async () => {
    try {
      await onSave!(listing!.path, name, false)
    } catch (reason) {
      const exists = reason instanceof ApiError && reason.status === 409
      if (!exists || !window.confirm(`${reason.message}. Replace it?`)) throw reason
      await onSave!(listing!.path, name, true)
    }
  })

  const go = (target: string) => { setError(null); setPath(target) }
  const entries = listing?.entries.filter((e) => mode === 'open' || e.kind !== 'csv') ?? []
  const importable = entries.some((e) => e.kind === 'csv' || e.kind === 'folder')

  return (
    <Modal title={mode === 'open' ? 'Open or import' : 'Save workspace'} onClose={onClose}>
      <div className="path">
        <button onClick={() => go(listing!.parent!)} disabled={!listing?.parent || busy}>
          ↑ Up
        </button>
        <span>{listing?.path}</span>
      </div>
      <ul className="files">
        {entries.map((entry) => (
          <li key={entry.path}>
            <button
              disabled={busy || (mode === 'save' && entry.kind === 'flowjo')}
              onClick={() => {
                if (entry.kind === 'folder') go(entry.path)
                else if (mode === 'save') setName(entry.name.replace(/\.cytomap$/, ''))
                else void run(() => onOpen!(entry))
              }}
            >
              <span>{entry.name}</span><small>{LABELS[entry.kind]}</small>
            </button>
          </li>
        ))}
        {listing && !entries.length && <li className="empty">Nothing to open in this folder</li>}
      </ul>
      {error && <p role="alert">{error}</p>}
      <footer>
        {mode === 'open' ? (
          <>
            <small>Choose a workspace or FlowJo file, or import a folder of CSV files.</small>
            <button
              className="primary"
              disabled={!importable || busy}
              onClick={() => run(() => onOpen!({
                name: listing!.path, path: listing!.path, kind: 'folder',
              }))}
            >
              {busy ? 'Working…' : 'Import CSVs from this folder'}
            </button>
          </>
        ) : (
          <form onSubmit={(event) => { event.preventDefault(); void save() }}>
            <input
              autoFocus aria-label="File name" placeholder="File name"
              value={name} onChange={(event) => setName(event.target.value)}
            />
            <button className="primary" disabled={!name.trim() || !listing || busy}>
              {busy ? 'Saving…' : 'Save'}
            </button>
          </form>
        )}
      </footer>
    </Modal>
  )
}
