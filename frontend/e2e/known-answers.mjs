// The whole app against answers worked out here, before and after starting it again: node e2e/known-answers.mjs
// Everything is done through the page, and read from the screen or from the files that it saves.
import assert from 'node:assert/strict'
import { copyFile, mkdir, mkdtemp, readdir, readFile, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { withApp } from './app.mjs'
import { importTissue, makeTissue } from './tissue.mjs'

const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-known-')))
const flowjo = fileURLToPath(new URL('../../legacy/Tests/test_data/3D/wsp/', import.meta.url))
const RADIUS = 30

const samples = await makeTissue(join(temporary, 'data'))

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length
const middle = (values) => {
  const sorted = values.toSorted((a, b) => a - b)
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.ceil((sorted.length - 1) / 2)]) / 2
}
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)
const near = (found, expected, what, within = 1e-6) =>
  assert.ok(Math.abs(Number(found) - expected) <= within * Math.max(1, Math.abs(expected)), `${what}: ${found} should be ${expected}`)
/** A file's rows, by the names of its columns. */
const parse = (text) => {
  const [heading, ...rows] = text.replace(/^\uFEFF/, '').trim().split(/\r?\n/).map((line) => line.split(',').map((v) => v.replaceAll('"', '')))
  return rows.map((row) => Object.fromEntries(heading.map((name, i) => [name, row[i]])))
}

/** Ways to use the page. */
function using(page) {
  page.on('dialog', (dialog) => dialog.accept())
  const pane = page.locator('.pane:visible')
  const folder = (path) => page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), path)
  const tick = async (form, group, ...names) => {
    const boxes = form.getByRole('group', { name: group, exact: true })
    for (const name of names) await boxes.getByRole('checkbox', { name, exact: true }).check()
  }
  const analyse = async (section, title, fill) => {
    await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
    await fill(pane.locator('form.analysis'))
    await pane.getByRole('button', { name: 'Run' }).click()
    await pane.locator('.results, .running [role=alert], form [role=alert]').waitFor({ timeout: 60_000 })
    const problem = pane.locator('[role=alert]')
    assert.equal(await problem.count() ? await problem.innerText() : '', '', title)
  }
  /** A table of the results, from the file that people would save. */
  const saved = async (title) => {
    const summary = pane.locator('summary').filter({ hasText: title })
    const download = page.waitForEvent('download')
    await summary.getByRole('link', { name: 'Save as CSV' }).click()
    return parse(await readFile(await (await download).path(), 'utf8'))
  }
  return { pane, folder, tick, analyse, saved }
}

/** Every calculation that must come out the same before and after the file is saved. */
async function check(page) {
  const { pane, folder, tick, analyse, saved } = using(page)

  await analyse('Statistics', 'Cellularity', async (form) => {
    await tick(form, 'Cell types', 'T', 'B')
    await form.getByRole('combobox', { name: 'Values' }).selectOption('Percentage of cells')
  })
  const shares = await saved('Percentage of cells')
  assert.deepEqual(shares.map((r) => r.Sample), samples.map((s) => s.name))
  samples.forEach(({ cells }, i) => {
    for (const type of ['T', 'B']) near(shares[i][type], (100 * cells.filter((c) => c.type === type).length) / cells.length, `% ${type}`)
  })
  // What is on the screen says the same.
  const shown = await pane.locator('table tbody tr').first().locator('td').allTextContents()
  near(shown[2], (100 * samples[0].cells.filter((c) => c.type === 'T').length) / samples[0].cells.length, 'shown', 1e-3)

  await analyse('Statistics', 'Compare channels between cell types', async (form) => {
    await tick(form, 'Cell types', 'T', 'B')
    await tick(form, 'Channels', 'CD3')
  })
  for (const row of await saved('Summary')) {
    const values = samples.find((s) => s.name === row.Sample).cells.filter((c) => c.type === row['Cell type']).map((c) => c.cd3)
    assert.equal(Number(row.Rows), values.length)
    near(row.Mean, mean(values), 'mean')
    near(row.Median, middle(values), 'median')
  }

  // Each cell in the saved files: its distance, neighbours and region.
  const out = join(temporary, `out-${Date.now()}`)
  await mkdir(out)
  await folder(out)
  await analyse('Export', 'Export tables as CSV', async (form) => {
    await tick(form, 'Channels', 'X', 'Y', 'CD3', 'Distance to T')
    await form.getByRole('combobox', { name: 'Include regions from' }).selectOption({ label: 'Zones' })
    await form.getByRole('button', { name: 'Choose…' }).click()
    await page.getByRole('button', { name: 'Use this folder' }).click()
  })
  assert.deepEqual((await readdir(out)).toSorted(), ['One.csv', 'Three.csv', 'Two.csv'])
  const left = []
  for (const { name, cells, border } of samples) {
    const rows = parse(await readFile(join(out, `${name}.csv`), 'utf8'))
    assert.equal(rows.length, cells.length)
    const place = (x, y) => `${Number(x).toFixed(2)} ${Number(y).toFixed(2)}`
    const found = new Map(rows.map((row) => [place(row.X, row.Y), row]))
    const t = cells.filter((c) => c.type === 'T')
    const sides = [new Map(), new Map()]
    for (const cell of cells) {
      const row = found.get(place(cell.x, cell.y))
      assert.ok(row, `${name} should have a cell at ${cell.x}, ${cell.y}`)
      near(row.CD3, cell.cd3, 'CD3')
      near(row['Distance to T'], Math.min(...t.filter((c) => c !== cell).map((c) => far(c, cell))), 'distance')
      const side = sides[Number(cell.x < border)]
      side.set(row.Zones, (side.get(row.Zones) ?? 0) + 1)
    }
    const [most, least] = sides.toReversed().map((side) => [...side].toSorted((a, b) => b[1] - a[1])[0])
    assert.notEqual(most[0], least[0], `${name} should have a different region on each side`)
    const right = (most[1] + least[1]) / cells.length
    assert.ok(right > 0.9, `${name}: only ${right} of its cells are in the region that they were made for`)
    left.push(most[0])
  }
  assert.equal(new Set(left).size, 1, 'the same side should have the same number in every sample')
  return { shares, left: left[0] }
}

try {
  let before
  await withApp([], async (page) => {
    const { pane, folder, tick, analyse, saved } = using(page)
    await importTissue(page, join(temporary, 'data'))
    await analyse('Distances and patterns', 'Measure distances', (form) => tick(form, 'Cell types', 'T'))
    await analyse('Neighbourhoods and regions', 'Make neighbourhoods', (form) => form.getByRole('textbox', { name: 'Radius' }).fill(String(RADIUS)))
    await analyse('Neighbourhoods and regions', 'Find regions or clusters', async (form) => {
      await tick(form, 'Cell types', 'T', 'B')
      await form.getByRole('combobox', { name: 'How many regions' }).selectOption('Choose myself')
      await form.getByRole('textbox', { name: 'Number of regions' }).fill('2')
      await form.getByRole('textbox', { name: 'Name for the result' }).fill('Zones')
    })

    await analyse('Distances and patterns', 'Nearest neighbours', async (form) => {
      await tick(form, 'Cell types', 'T', 'B')
      await form.getByRole('combobox', { name: 'Neighbours' }).selectOption('All cells within a distance')
      await form.getByRole('textbox', { name: 'Distance', exact: true }).fill('20')
    })
    for (const { name, cells } of samples) {
      const rows = await saved(`${name}: % of neighbours`)
      for (const [i, centre] of ['T', 'B'].entries()) {
        const each = cells.filter((c) => c.type === centre)
          .map((c) => cells.filter((other) => other !== c && far(c, other) <= 20))
          .filter((around) => around.length)
          .map((around) => (100 * around.filter((o) => o.type === 'T').length) / around.length)
        near(rows[i].T, mean(each), `${name}: neighbours of ${centre}`)
      }
    }
    before = await check(page)

    await folder(temporary)
    await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
    await page.getByRole('textbox', { name: 'File name' }).fill('study')
    await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    assert.equal(await pane.count(), 1)
  })
  console.log('every number is right, on the screen and in saved files')

  await withApp([join(temporary, 'study.cytomap')], async (page) => {
    await page.locator('canvas').first().waitFor()
    assert.deepEqual(await check(page), before)
  })
  console.log('and again after starting the app and opening the file')

  // FlowJo saved its own number of cells for each gate.
  const gates = {}
  const wsp = await readFile(join(flowjo, '20190617_Settings2_LN1_9.wsp'), 'utf8')
  const fcs = '20190113_auLN_Settings2_LN1_All.fcs'
  const start = wsp.indexOf('<SampleNode', wsp.indexOf(`/${fcs}`))
  for (const [, tag] of wsp.slice(start, wsp.indexOf('</SampleNode>', start)).matchAll(/<Population ([^>]*)>/g)) {
    gates[tag.match(/name="([^"]*)"/)[1]] = Number(tag.match(/count="([^"]*)"/)[1])
  }
  assert.equal(Object.keys(gates).length, 22)
  await mkdir(join(temporary, 'flowjo'))
  for (const name of ['20190617_Settings2_LN1_9.wsp', fcs]) await copyFile(join(flowjo, name), join(temporary, 'flowjo', name))
  await withApp([join(temporary, 'flowjo', '20190617_Settings2_LN1_9.wsp')], async (page) => {
    const list = page.locator('.pane:visible').getByRole('list', { name: 'Cell types' }).locator('button[aria-pressed]')
    await list.first().waitFor({ timeout: 60_000 })
    const found = await list.evaluateAll((all) => all.map((b) => [...b.children].map((c) => c.textContent)))
    assert.equal(found.length, 22)
    for (const [name, count] of found) {
      // FlowJo places the edges of drawn gates a little differently.
      const [ours, theirs] = [Number(count.replaceAll(/\D/g, '')), gates[name]]
      assert.ok(Math.abs(ours - theirs) <= Math.max(5, 0.02 * theirs), `${name}: ${ours} should be about ${theirs}`)
    }
  })
  console.log('FlowJo gates hold as many cells as FlowJo says')
} finally {
  await rm(temporary, { recursive: true, force: true })
}
