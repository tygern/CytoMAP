/** Save things the interface made as files. */
import type { PlotDeck } from './SharedDrawing'

export function saveBlob(name: string, blob: Blob) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(blob)
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000)
}

export const saveText = (name: string, text: string) =>
  // The mark tells Excel that names may hold accents and symbols.
  saveBlob(name, new Blob(['\ufeff', text], { type: 'text/csv' }))

/** Combine the drawn points with their axes into one PNG. */
export async function savePicture(
  name: string, deck: PlotDeck | null, axes: SVGSVGElement | null, dark: boolean,
) {
  const canvas = deck?.getCanvas()
  if (!deck || !canvas) throw new Error('The plot is still being drawn. Try again in a moment')
  // Browsers clear the drawing after showing it, so draw it again just before copying.
  deck.redraw('Saving a picture')
  const ratio = canvas.width / canvas.clientWidth
  const whole = document.createElement('canvas')
  const box = axes?.getBoundingClientRect() ?? canvas.getBoundingClientRect()
  whole.width = box.width * ratio
  whole.height = box.height * ratio
  const context = whole.getContext('2d')!
  context.fillStyle = dark ? '#0c0c0f' : '#ffffff'
  context.fillRect(0, 0, whole.width, whole.height)
  const own = canvas.getBoundingClientRect()
  context.drawImage(canvas, (own.left - box.left) * ratio, (own.top - box.top) * ratio)
  if (axes) {
    const copy = axes.cloneNode(true) as SVGSVGElement
    copy.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
    copy.setAttribute('font-family', 'sans-serif')
    copy.setAttribute('font-size', '11')
    const picture = new Image()
    picture.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(copy))}`
    await picture.decode()
    context.drawImage(picture, 0, 0, whole.width, whole.height)
  }
  const blob = await new Promise<Blob | null>((resolve) => { whole.toBlob(resolve) })
  if (!blob) throw new Error('The browser could not make the picture. Try a smaller window')
  saveBlob(name, blob)
}
