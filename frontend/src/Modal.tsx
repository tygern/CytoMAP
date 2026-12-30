import { useEffect, useRef, type ReactNode } from 'react'

export function Modal({ title, onClose, children }: {
  title: string
  /** May decide to stay open. */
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
      onCancel={(event) => {
        event.preventDefault()
        // Leave the current box first, so that what was typed there is kept.
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
        onClose()
      }}
      // Browsers close it by themselves if people press Escape again.
      onClose={(event) => {
        event.currentTarget.showModal()
        onClose()
      }}
    >
      <header>
        <h2>{title}</h2>
        <button onClick={onClose} aria-label="Close">✕</button>
      </header>
      {children}
    </dialog>
  )
}
