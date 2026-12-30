/** Text size and light or dark, kept for next time. */
import { useSyncExternalStore } from 'react'

const NAME = 'cytomap:look'
export const THEMES = ['Light', 'Dark'] as const
export const TEXT_SIZES = { 'Small text': 0.88, 'Normal text': 1, 'Large text': 1.15, 'Very large text': 1.3 } as const
export interface Look { theme: (typeof THEMES)[number]; text: keyof typeof TEXT_SIZES }

function remembered(): Look {
  let found: Partial<Look> = {}
  try { found = JSON.parse(localStorage.getItem(NAME) ?? '{}') as Partial<Look> } catch { /* Start again. */ }
  return {
    theme: THEMES.find((t) => t === found.theme) ?? 'Light',
    text: found.text && found.text in TEXT_SIZES ? found.text : 'Normal text',
  }
}

let look = remembered()
const listeners = new Set<() => void>()
const apply = () => {
  document.documentElement.dataset.theme = look.theme.toLowerCase()
  document.documentElement.style.setProperty('--text', String(TEXT_SIZES[look.text]))
}
apply()

export function changeLook(change: Partial<Look>) {
  look = { ...look, ...change }
  localStorage.setItem(NAME, JSON.stringify(look))
  apply()
  listeners.forEach((listener) => listener())
}

export const useLook = () => useSyncExternalStore((listener) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}, () => look)
