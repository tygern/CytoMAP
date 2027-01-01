// Made-up tissue, the same every time, and a way to import it through the page.
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

/** Random numbers that are the same every time. */
function randomFrom(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
  }
}

/** Save three samples as CSV files. T cells are mostly to the left of a border, which is in a different place in each
 * sample, and B cells to its right. They are in the order that the page lists them. */
export async function makeTissue(folder) {
  const samples = ['One', 'Two', 'Three'].map((name, s) => {
    const random = randomFrom(s + 1)
    const border = 150 + 50 * s
    const cells = Array.from({ length: 500 + 150 * s }, () => {
      const [x, y] = [random() * 400, random() * 200]
      const type = (x < border) === (random() < 0.93) ? 'T' : 'B'
      return { x: +x.toFixed(2), y: +y.toFixed(2), type, cd3: +((type === 'T' ? 9 : 2) + random()).toFixed(3), size: +(5 + 3 * random()).toFixed(3) }
    })
    return { name, cells, border }
  })
  for (const { name, cells } of samples) {
    await mkdir(join(folder, name), { recursive: true })
    for (const type of ['T', 'B']) {
      const rows = cells.filter((c) => c.type === type).map((c) => `${c.x},${c.y},${c.cd3},${c.size}`)
      await writeFile(join(folder, name, `export_${type}.csv`), `Position X,Position Y,CD3,Size\n${rows.join('\n')}\n`)
    }
  }
  return samples.toSorted((a, b) => a.name.localeCompare(b.name))
}

export async function importTissue(page, folder) {
  await page.evaluate((path) => localStorage.setItem('cytomap:last-folder', path), folder)
  await page.getByRole('button', { name: 'Choose files…' }).click()
  await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
  await page.getByRole('button', { name: 'Import 3 samples' }).click()
  await page.getByRole('dialog').waitFor({ state: 'detached', timeout: 60_000 })
}
