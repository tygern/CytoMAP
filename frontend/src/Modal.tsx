import { useEffect, useRef, type ReactNode } from 'react'

export function Modal({ title, onClose, children }: {
  title: string
  onClose: () => void
  children: ReactNode
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current!
    if (!element.open) element.showModal()
  }, [])
  return (
    <dialog
      ref={dialog}
      aria-label={title}
      onCancel={(event) => { event.preventDefault(); onClose() }}
    >
      <header>
        <h2>{title}</h2>
        <button onClick={onClose} aria-label="Close">✕</button>
      </header>
      {children}
    </dialog>
  )
}
