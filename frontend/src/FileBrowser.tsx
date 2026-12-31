import { useEffect, useState } from 'react'
import {
  ApiError, describeError, listFolder, type FileEntry, type FolderListing,
} from './api'
import { Modal } from './Modal'

const LAST_FOLDER = 'cytomap:last-folder'
const LABELS = {
  folder: 'Folder', csv: 'CSV', flowjo: 'FlowJo', workspace: 'CytoMAP', image: 'Image',
}
type Mode = 'open' | 'save' | 'folder' | 'csv' | 'image' | 'workspace'
const TITLES: Record<Mode, string> = {
  open: 'Open or import', save: 'Save workspace', folder: 'Choose a folder',
  csv: 'Choose a CSV file', image: 'Choose an image', workspace: 'Choose a workspace',
}
const SHOWN: Record<Mode, FileEntry['kind'][]> = {
  open: ['folder', 'csv', 'flowjo', 'workspace'], save: ['folder', 'workspace'],
  folder: ['folder'], csv: ['folder', 'csv'], image: ['folder', 'image'],
  workspace: ['folder', 'workspace'],
}

interface Props {
  mode: Mode
  /** Where to start, instead of the last folder used. */
  folder?: string
  initialName?: string
  onClose: () => void
  /** Resolves once the file is dealt with; a rejection is shown to the user. */
  onOpen?: (entry: FileEntry) => Promise<void>
  onSave?: (folder: string, name: string, overwrite: boolean) => Promise<void>
}

export function FileBrowser({ mode, folder, initialName = '', onClose, onOpen, onSave }: Props) {
  const [path, setPath] = useState<string | undefined>(
    () => folder ?? localStorage.getItem(LAST_FOLDER) ?? undefined,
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
      // Another file may be in the way, or this one may have been changed by somebody else.
      if (!(reason instanceof ApiError && reason.canReplace) || !window.confirm(`${reason.message}. Replace it?`)) throw reason
      await onSave!(listing!.path, name, true)
    }
  })

  const go = (target: string) => { setError(null); setPath(target) }
  const entries = listing?.entries.filter((e) => SHOWN[mode].includes(e.kind)) ?? []
  const importable = entries.some((e) => e.kind === 'csv' || e.kind === 'folder')

  return (
    <Modal title={TITLES[mode]} onClose={onClose}>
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
              disabled={busy}
              onClick={() => {
                if (entry.kind === 'folder') go(entry.path)
                else if (mode === 'save') setName(entry.name.replace(/\.cytomap$/, ''))
                else void run(() => onOpen!(entry))
              }}
            >
              <span>{entry.name}</span><small>{entry.kind === 'csv' && /\.xls[xm]?$/i.test(entry.name) ? 'Excel' : LABELS[entry.kind]}</small>
            </button>
          </li>
        ))}
        {listing && !entries.length && <li className="empty">Nothing to open in this folder</li>}
      </ul>
      {error && <p role="alert">{error}</p>}
      <footer>
        {mode === 'open' ? (
          <>
            <small>Choose a workspace or FlowJo file, or import a folder of CSV or Excel files.</small>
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
        ) : mode === 'folder' ? (
          <button
            className="primary" disabled={!listing || busy}
            onClick={() => run(() => onOpen!({
              name: listing!.path, path: listing!.path, kind: 'folder',
            }))}
          >
            Use this folder
          </button>
        ) : mode === 'save' && (
          <form onSubmit={(event) => { event.preventDefault(); void save() }}>
            <input
              autoFocus aria-label="File name" placeholder="File name"
              value={name} readOnly={busy} onChange={(event) => setName(event.target.value)}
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
