/** One WebGL drawing, moved to whichever plot is on screen. Browsers allow only a few at a time. */
import type { Deck, OrbitView, OrthographicView } from '@deck.gl/core'
import { DeckGL, type DeckGLProps } from '@deck.gl/react'
import { useState, useSyncExternalStore, type MouseEvent, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'

type PlotView = OrbitView | OrthographicView
export type PlotDeck = Deck<PlotView>

interface Contents {
  deck: DeckGLProps<PlotView>
  onPointerDown: (event: PointerEvent<HTMLDivElement>) => void
  onClick: (event: MouseEvent<HTMLDivElement>) => void
}

/** deck.gl would choose WebGPU where it can. Using WebGL everywhere means every computer runs, and our
 * tests check, the same drawing code. */
const GRAPHICS = { type: 'webgl' } as const

const holder = document.createElement('div')
holder.style.cssText = 'position: absolute; inset: 0'
let contents: Contents | null = null
const listeners = new Set<() => void>()
const listen = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

export const sharedDeck: { current: PlotDeck | null } = { current: null }

/** Move the drawing into `place` and change what it shows. */
export function showDrawing(place: HTMLElement, next: Contents) {
  if (holder.parentElement !== place) place.append(holder)
  contents = next
  listeners.forEach((listener) => listener())
}

/** Goes in the page once. */
export function SharedDrawing() {
  const shown = useSyncExternalStore(listen, () => contents)
  const [started, setStarted] = useState(false)
  const [failed, setFailed] = useState(false)
  if (failed) {
    return createPortal(
      <div role="alert" className="no-graphics">
        <b>This browser cannot draw plots</b>
        <p>
          In its settings, search for “graphics acceleration” and turn it on, then restart the browser.
          You can also try Chrome, Edge or Firefox, or update this computer’s graphics driver.
        </p>
        <p>Your data is safe, and the analyses still work.</p>
      </div>,
      holder,
    )
  }
  return shown && createPortal(
    <div
      style={{ position: 'absolute', inset: 0 }}
      onPointerDown={shown.onPointerDown} onClick={shown.onClick}
    >
      <DeckGL
        {...shown.deck} ref={sharedDeck} deviceProps={GRAPHICS}
        onDeviceInitialized={() => setStarted(true)}
        onError={(error) => {
          console.error(error)
          if (!started) setFailed(true)
        }}
      />
    </div>,
    holder,
  )
}
