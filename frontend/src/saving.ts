/** Save things the interface made as files. */
import type { PlotDeck } from './SharedDrawing'

export const PICTURES = { PNG: 'image/png', JPEG: 'image/jpeg', TIFF: 'image/tiff' } as const
export type PictureKind = keyof typeof PICTURES

/** What the colours mean, to draw in the corner of a saved picture. */
export interface Key {
  bar?: { title: string; low: string; high: string; colours: string[] }
  items: { name: string; colour: string }[]
}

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

export async function saveCanvas(name: string, kind: PictureKind, canvas: HTMLCanvasElement) {
  const blob = kind === 'TIFF' ? tiff(canvas)
    : await new Promise<Blob | null>((resolve) => { canvas.toBlob(resolve, PICTURES[kind], 0.95) })
  if (!blob) throw new Error('The browser could not make the picture. Try a smaller window')
  saveBlob(`${name}.${{ PNG: 'png', JPEG: 'jpg', TIFF: 'tif' }[kind]}`, blob)
}

/** Combine the drawn points with their axes and key into one picture. */
export async function savePicture(
  name: string, kind: PictureKind, deck: PlotDeck | null, axes: SVGSVGElement | null, dark: boolean, key: Key,
) {
  const canvas = deck?.getCanvas()
  if (!deck || !canvas) throw new Error('The plot is still being drawn. Try again in a moment')
  // The drawing takes up changes on the next frame, and the key already has them.
  for (let i = 0; i < 2; i++) await new Promise((next) => { requestAnimationFrame(next) })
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
  context.scale(ratio, ratio)
  drawKey(context, key, whole.width / ratio, whole.height / ratio, dark)
  await saveCanvas(name, kind, whole)
}

/** Split text into lines no wider than `limit`, unless one word is. */
function wrapped(text: string, limit: number, wide: (text: string) => number): string[] {
  const lines = ['']
  for (const word of text.split(' ')) {
    const longer = lines.at(-1) ? `${lines.at(-1)} ${word}` : word
    if (lines.at(-1) && wide(longer) > limit) lines.push(word)
    else lines[lines.length - 1] = longer
  }
  return lines
}

function drawKey(context: CanvasRenderingContext2D, key: Key, width: number, height: number, dark: boolean) {
  if (!key.bar && !key.items.length) return
  context.font = '12px sans-serif'
  context.textBaseline = 'middle'
  const wide = (text: string) => context.measureText(text).width
  const lines = key.bar ? wrapped(key.bar.title, 170, wide) : []
  const bar = key.bar ? 142 + 16 * lines.length : 0
  const room = Math.max(1, Math.floor((height - 60 - bar) / 17))
  const items = key.items.length > room
    ? [...key.items.slice(0, room - 1), { name: `and ${key.items.length - room + 1} more`, colour: '' }] : key.items
  const across = 16 + Math.max(
    ...lines.map(wide), ...(key.bar ? [22 + wide(key.bar.low), 22 + wide(key.bar.high)] : []),
    ...items.map((i) => 16 + wide(i.name)),
  )
  const down = 12 + bar + 17 * items.length
  const [left, top] = [width - across - 18, 18]
  context.fillStyle = dark ? '#0c0c0fcc' : '#ffffffd9'
  context.fillRect(left, top, across, down)
  const ink = dark ? '#f2f2f2' : '#1c2530'
  if (key.bar) {
    const shade = context.createLinearGradient(0, top + 136, 0, top + 6)
    key.bar.colours.forEach((c, i) => shade.addColorStop(i / (key.bar!.colours.length - 1), c))
    context.fillStyle = shade
    context.fillRect(left + 8, top + 6, 14, 130)
    context.fillStyle = ink
    context.fillText(key.bar.high, left + 28, top + 12)
    context.fillText(key.bar.low, left + 28, top + 130)
    lines.forEach((line, i) => context.fillText(line, left + 8, top + 150 + 16 * i))
  }
  items.forEach(({ name, colour }, i) => {
    const y = top + bar + 14 + 17 * i
    if (colour) {
      context.fillStyle = colour
      context.beginPath()
      context.arc(left + 13, y, 5, 0, 2 * Math.PI)
      context.fill()
    }
    context.fillStyle = ink
    context.fillText(name, left + 24, y)
  })
}

/** Browsers cannot write TIFF, so make a plain uncompressed one. */
function tiff(canvas: HTMLCanvasElement): Blob {
  const { width, height } = canvas
  const pixels = canvas.getContext('2d')!.getImageData(0, 0, width, height).data
  const tags: [number, number, number, number][] = [
    // Number, type (3 is 16 bits, 4 is 32), how many, and the value or where it is.
    [256, 4, 1, width], [257, 4, 1, height], [258, 3, 3, 0], [259, 3, 1, 1], [262, 3, 1, 2],
    [273, 4, 1, 0], [277, 3, 1, 3], [278, 4, 1, height], [279, 4, 1, 3 * width * height],
  ]
  const end = 8 + 2 + 12 * tags.length + 4
  tags[2][3] = end
  tags[5][3] = end + 6
  const bytes = new Uint8Array(end + 6 + 3 * width * height)
  const view = new DataView(bytes.buffer)
  view.setUint32(0, 0x49492a00)
  view.setUint32(4, 8, true)
  view.setUint16(8, tags.length, true)
  tags.forEach(([number, type, count, value], i) => {
    const at = 10 + 12 * i
    view.setUint16(at, number, true)
    view.setUint16(at + 2, type, true)
    view.setUint32(at + 4, count, true)
    if (type === 3 && count === 1) view.setUint16(at + 8, value, true)
    else view.setUint32(at + 8, value, true)
  })
  for (let i = 0; i < 3; i++) view.setUint16(end + 2 * i, 8, true)
  for (let from = 0, to = end + 6; from < pixels.length; from += 4) {
    bytes[to++] = pixels[from]
    bytes[to++] = pixels[from + 1]
    bytes[to++] = pixels[from + 2]
  }
  return new Blob([bytes], { type: PICTURES.TIFF })
}
