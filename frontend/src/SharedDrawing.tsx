/**
 * One WebGL drawing, moved to whichever plot is on screen. Browsers allow only a few at a time, and
 * computers without a graphics card may allow just one.
 */
import type { Deck, OrbitView, OrthographicView } from '@deck.gl/core'
import { DeckGL, type DeckGLProps } from '@deck.gl/react'
import { useSyncExternalStore, type MouseEvent, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'

type PlotView = OrbitView | OrthographicView
export type PlotDeck = Deck<PlotView>

interface Contents {
  deck: DeckGLProps<PlotView>
  onPointerDown: (event: PointerEvent<HTMLDivElement>) => void
  onClick: (event: MouseEvent<HTMLDivElement>) => void
}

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
  return shown && createPortal(
    <div
      style={{ position: 'absolute', inset: 0 }}
      onPointerDown={shown.onPointerDown} onClick={shown.onClick}
    >
      <DeckGL {...shown.deck} ref={sharedDeck} />
    </div>,
    holder,
  )
}
