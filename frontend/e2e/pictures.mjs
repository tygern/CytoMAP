// Remake the README's screenshots, from made-up tissue: node e2e/pictures.mjs [FOLDER]
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { withApp } from './app.mjs'

const folder = process.argv[2] ?? fileURLToPath(new URL('../../docs/images', import.meta.url))
const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-pictures-')))

/** Random numbers that are the same every time. */
function randomFrom(seed) {
  const next = () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
  }
  return { next, normal: () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next()) }
}

// An oval with round follicles near its edge, and a pocket at the bottom. Loosely like a lymph node.
const FOLLICLES = [[-1450, 250], [-1000, 800], [-250, 1010], [560, 960], [1230, 600], [1530, -60]]
const MARKERS = ['CD3', 'B220', 'CD11c', 'CD169']
const TYPES = {
  'T cells': { bright: 'CD3', number: 17000, likely: (p) => (p.follicle < 1 ? 0.06 : p.pocket < 1 ? 0.12 : p.out < 0.8 ? 1 : 0.3) },
  'B cells': { bright: 'B220', number: 13000, likely: (p) => (p.follicle < 1 ? 1 : p.pocket < 1 ? 0.12 : 0.04) },
  'Dendritic cells': { bright: 'CD11c', number: 3200, likely: (p) => (p.follicle < 1 ? 0.06 : p.follicle < 1.35 ? 1 : p.pocket < 1 ? 0.2 : 0.3) },
  Macrophages: { bright: 'CD169', number: 4200, likely: (p) => (p.pocket < 1 ? 1 : p.out > 0.93 ? 0.9 : 0.03) },
}

async function makeSample(name, seed) {
  const { next, normal } = randomFrom(seed)
  await mkdir(join(temporary, 'data', name), { recursive: true })
  const follicles = FOLLICLES.map(([x, y]) => [x + 60 * normal(), y + 40 * normal(), 330 + 60 * next()])
  for (const [type, { bright, number, likely }] of Object.entries(TYPES)) {
    const rows = [['Position X', 'Position Y', 'Position Z', ...MARKERS].join(',')]
    while (rows.length <= number) {
      const [x, y] = [4400 * (next() - 0.5), 3000 * (next() - 0.5)]
      const wobble = 1 + 0.03 * Math.sin(5 * Math.atan2(y, x) + seed)
      const out = Math.hypot(x / 2100, y / 1400) / wobble
      if (out > 1) continue
      const place = {
        out,
        follicle: Math.min(...follicles.map(([a, b, r]) => Math.hypot(x - a, y - b) / r)) + 0.06 * normal(),
        pocket: Math.hypot((x - 150) / 1050, (y + 1050) / 480) + 0.08 * normal(),
      }
      if (next() > likely(place)) continue
      const values = MARKERS.map((m) => Math.exp((m === bright ? 5 : 2) + 0.5 * normal()))
      rows.push([x + 2200, y + 1500, 40 * next(), ...values].map((v) => v.toFixed(1)).join(','))
    }
    await writeFile(join(temporary, 'data', name, `${type}.csv`), rows.join('\n'))
  }
}

try {
  await makeSample('Made-up tissue 1', 1)
  await makeSample('Made-up tissue 2', 2)
  await withApp([], async (page) => {
    const pane = page.locator('.pane:visible')
    const shot = async (name) => {
      await page.mouse.move(0, 0)
      await page.waitForTimeout(1500)
      await page.screenshot({ path: join(folder, `${name}.png`) })
    }
    const analyse = async (section, title, fill) => {
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      const form = pane.locator('form.analysis')
      await fill(form)
      await form.getByRole('button', { name: 'Run' }).click()
      await pane.locator('.results').waitFor({ timeout: 120_000 })
    }
    const tickAll = (form, group) =>
      form.getByRole('group', { name: group, exact: true }).getByRole('checkbox', { name: 'All', exact: true }).check()

    await page.evaluate((path) => localStorage.setItem('cytomap:last-folder', path), join(temporary, 'data'))
    await page.getByRole('button', { name: 'Choose files…' }).click()
    await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
    await page.getByRole('button', { name: /^Import \d+ sample/ }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached', timeout: 60_000 })

    for (const [i, type] of Object.keys(TYPES).entries()) {
      await pane.getByRole('button', { name: new RegExp(`^${type}`) }).click({ modifiers: i ? ['Shift'] : [] })
    }
    await pane.getByText('Appearance', { exact: true }).click()
    await pane.getByRole('checkbox', { name: 'Dark background' }).check()
    await pane.getByText('Appearance', { exact: true }).click()
    await shot('cell-types')

    await analyse('Neighbourhoods and regions', 'Make neighbourhoods', (form) => form.getByRole('textbox', { name: 'Radius' }).fill('100'))
    await analyse('Neighbourhoods and regions', 'Find regions or clusters', async (form) => {
      await tickAll(form, 'Cell types')
      await form.getByRole('combobox', { name: 'How many regions' }).selectOption('Choose myself')
      await form.getByRole('textbox', { name: 'Number of regions' }).fill('5')
    })
    await page.getByRole('tab', { name: 'Plot 1' }).click()
    await page.getByRole('combobox', { name: 'Rows to plot' }).selectOption('raster')
    await page.getByLabel('Colour by').selectOption({ label: 'Regions' })
    await pane.locator('.legend button').first().waitFor()
    await pane.getByRole('checkbox', { name: 'Show the rest in grey' }).uncheck()
    await pane.getByText('Appearance', { exact: true }).click()
    await pane.getByRole('checkbox', { name: 'Dark background' }).uncheck()
    await pane.getByText('Appearance', { exact: true }).click()
    await shot('regions')

    await analyse('Regions', 'Region interactions', (form) => form.getByRole('combobox', { name: 'Model' }).selectOption({ index: 1 }))
    await shot('interactions')
  }, { screen: { deviceScaleFactor: 1.5 } })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
