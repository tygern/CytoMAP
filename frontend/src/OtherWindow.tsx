import { useEffect, useState } from 'react'
import { askWindow, TAKEN_OVER } from './api'

/** Whether CytoMAP has been opened in another window since. Every request finds out, and so does coming back here. */
export function useTakenOver() {
  const [taken, setTaken] = useState(false)
  useEffect(() => {
    const notice = () => setTaken(true)
    // Any other problem will show when something is asked for.
    const look = () => { askWindow().catch(() => {}) }
    window.addEventListener(TAKEN_OVER, notice)
    window.addEventListener('focus', look)
    document.addEventListener('visibilitychange', look)
    return () => {
      window.removeEventListener(TAKEN_OVER, notice)
      window.removeEventListener('focus', look)
      document.removeEventListener('visibilitychange', look)
    }
  }, [])
  return taken
}

/** Covers everything, so that nothing here can be used. */
export function OtherWindow() {
  useEffect(() => {
    // Escape would close this, or bring a dialog under it to the front.
    const stay = (event: KeyboardEvent) => { if (event.key === 'Escape') event.preventDefault() }
    window.addEventListener('keydown', stay, true)
    return () => window.removeEventListener('keydown', stay, true)
  }, [])
  return (
    <dialog ref={(dialog) => { if (dialog && !dialog.open) dialog.showModal() }} className="other-window" aria-label="CytoMAP is open in another window">
      <h2>CytoMAP is open in another window</h2>
      <p>Your workspace is safe. Using it here loads this page again, without its plots, its results, or anything typed here that was not saved.</p>
      <footer><button className="primary" onClick={() => location.reload()}>Use it here</button></footer>
    </dialog>
  )
}
