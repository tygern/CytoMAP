/** How the chosen points look. None of this changes which points they are. */
import { useState } from 'react'
import { useLook } from '../look'
import type { Marker } from '../PlotCanvas'

export interface Style {
  hidden?: boolean
  colour?: string
  size?: number
  marker?: Marker
  opacity?: number
  /** Use the series colour even when colouring by something. */
  plain?: boolean
}

export function useAppearance() {
  const { theme } = useLook()
  const [look, setLook] = useState({
    bars: 60, percent: false, smoothness: 0.03,
    /** Whether to show the points that were left out. */
    grey: true,
    map: 'Rainbow', size: 1.5, opacity: 0.6, noRegion: '#c8c8c8',
    /** Light or dark as chosen for this plot, or null to follow the rest of the page. */
    darkChoice: null as boolean | null,
    /** The series from back to front, as far as anybody has moved them. */
    order: [] as string[],
  })
  const [styles, setStyles] = useState<Record<string, Style>>({})
  const [angles, setAngles] = useState<[number, number]>([-37, 30])
  return {
    ...look, styles, setStyles, angles, setAngles,
    dark: look.darkChoice ?? theme === 'Dark',
    change: (next: Partial<typeof look>) => setLook((old) => ({ ...old, ...next })),
  }
}
export type Appearance = ReturnType<typeof useAppearance>
