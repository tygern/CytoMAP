// Check that nothing is saved, drawn or labelled wrongly while things change: node e2e/second.mjs [SCREENSHOT_FOLDER]
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { countAlong, curvedPieces, limitsConflict, makeScales, plainAxis, withinLimits } from '../src/plotMath.ts'
import { withApp } from './app.mjs'

const screenshots = process.argv[2]
const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))

// On a log axis, an edge that is straight on the tissue is a curve, and stops where the axis does.
{
  const scales = makeScales([1, 0].map((log) => ({
    columns: [Float32Array.of(1, 1000)], settings: { ...plainAxis, log: Boolean(log) },
  })), false, [1, 1])
  const [low, high] = [scales[0].low, scales[0].high]
  const value = (x) => 10 ** (low + (x / 1000) * (high - low))
  const square = curvedPieces([[-500, 1], [500, 1], [500, 900], [-500, 900]], scales)
  assert.equal(square.flat().filter(([x]) => value(x) > 501).length, 0)
  // The left side has no place. Nothing joins the edges that led to it, which go on past the left of the plot.
  assert.ok(square.length === 1 && [square[0][0], square[0].at(-1)].every(([x]) => x < 0))
  const [slope] = curvedPieces([[1, 1], [1000, 1000], [1000, 1]], scales)
  const middle = slope.filter(([x, y]) => x > 1 && x < 999 && y > 1)
  assert.ok(middle.length > 10 && middle.every(([x, y]) => Math.abs((y / 1000) * 999 + 1 - value(x)) < 2))
}

// Limits choose cells whatever is drawn, and only an end that nobody chose moves to make room.
{
  const values = Float32Array.of(0, 0.1, 0.2)
  for (const [low, high, count] of [[0.2, null, 1], [0.21, null, 0], [null, -1, 0], [0.1, 0.1, 1], [0.2, 0.1, 0]]) {
    const settings = { ...plainAxis, low, high }
    const [scale] = makeScales([{ columns: [values], settings }], false, [1])
    assert.equal(values.filter(withinLimits(settings)).length, count, `${low} to ${high}`)
    assert.ok(scale.high > scale.low, `${low} to ${high}`)
    assert.equal(limitsConflict(settings), low === 0.2 && high === 0.1)
    if (high === null) assert.equal(scale.low, Math.fround(low))
    if (low === null) assert.equal(scale.high, high)
  }
}

// Flipping a histogram only turns it round, even for values on the edge of a bar.
{
  const values = Float32Array.from({ length: 16 }, (_, i) => [0, 49, 50, 100][i % 4])
  const bars = (reverse) => {
    const [scale] = makeScales([{ columns: [values], settings: { ...plainAxis, reverse } }], false, [1])
    return [...countAlong(scale, values, 60)]
  }
  assert.deepEqual(bars(false).filter(Boolean), [4, 4, 4, 4])
  assert.deepEqual(bars(true), bars(false).toReversed())
}

// Every sample has 400 cells of CD3, and 100 of them are also Ki67. A fifth of all cells have no Gap.
const row = (offset) => (i) => `${(i % 20) + offset},${Math.floor(i / 20)},${i + 1},${i % 5 ? i + 1 : ''},${i % 2 ? 0 : i + 1},${(i % 4) / 10}`
for (const [sample, offset] of [['A', 0], ['B', 5], ['C', 10]]) {
  await mkdir(join(temporary, 'data', sample), { recursive: true })
  for (const [type, number] of [['CD3', 400], ['Ki67', 100]]) {
    const rows = Array.from({ length: number }, (_, i) => row(offset)(i)).join('\n')
    await writeFile(join(temporary, 'data', sample, `export_${type}.csv`), `Position X,Position Y,Marker,Gap,Low,Tenth\n${rows}\n`)
  }
}

try {
  await withApp([], async (page) => {
    const questions = []
    let answer = true
    page.on('dialog', async (dialog) => {
      questions.push(dialog.message())
      await (answer === false ? dialog.dismiss() : dialog.accept(answer === true ? undefined : answer))
    })
    const sent = []
    page.on('request', (r) => r.method() !== 'GET' && sent.push([`${r.method()} ${new URL(r.url()).pathname}`, r]))
    const bodies = (what) => sent.filter(([name]) => name === what).map(([, r]) => r.postDataJSON())
    const pane = page.locator('.pane:visible')
    const button = (name) => pane.getByRole('button', { name, exact: true })
    const dialog = page.getByRole('dialog')
    const status = pane.getByRole('status')
    const says = (text) => status.filter({ hasText: text }).waitFor()
    const warns = (text) => page.locator('.banner[role=alert]').filter({ hasText: text }).waitFor()
    const loaded = () => pane.locator('.plot[data-ready]').waitFor()
    const choose = async (label, option) => {
      await pane.getByLabel(label).first().selectOption({ label: option })
      await loaded()
    }
    const click = async (x, y) => {
      const box = await pane.locator('.canvas').boundingBox()
      await page.mouse.click(box.x + x * box.width, box.y + y * box.height)
    }
    const rectangle = async () => {
      await button('Draw rectangle').click()
      await click(0.3, 0.3)
      await click(0.7, 0.7)
    }
    const named = async (name) => {
      await dialog.getByRole('textbox', { name: 'Name', exact: true }).fill(name)
      await dialog.getByRole('button', { name: 'Save' }).click()
      await dialog.waitFor({ state: 'detached' })
    }
    const gate = async (name) => {
      await rectangle()
      await says('%')
      await button('Save…').click()
      await named(name)
      await loaded()
    }
    const type = (name) => pane.getByRole('list', { name: 'Cell types' }).getByRole('button', { name: new RegExp(`^${name}\\b`) })
    const change = (name, what) => pane.getByRole('combobox', { name: `Change ${name}` }).selectOption({ label: what })
    const open = (section) => pane.locator('summary', { hasText: section }).click()
    const samples = pane.getByRole('group', { name: 'Samples to plot' })
    const sample = (name) => samples.getByRole('checkbox', { name, exact: true })
    const look = (name) => page.getByRole('tab', { name }).click()
    const folder = (path) => page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), path)
    const form = async (section, title) => {
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      return pane.locator('form.analysis')
    }
    const finished = () => pane.locator('.results').waitFor({ timeout: 60_000 })
    const csv = async (which) => {
      const download = page.waitForEvent('download')
      await pane.getByLabel('Save as CSV').selectOption(which)
      return (await readFile(await (await download).path(), 'utf8')).replace('\ufeff', '').split('\n')
        .map((line) => line.replace(/"([^"]*)"/g, (_, text) => text.replaceAll(', ', ' ')).split(','))
    }
    /** Hold back answers until told to go on. */
    const hold = async (url) => {
      let release
      const held = new Promise((resolve) => { release = resolve })
      await page.route(url, async (route) => { await held; await route.continue().catch(() => {}) })
      return async () => { release(); await page.unroute(url) }
    }
    const fail = (url) => page.route(url, (route) => route.fulfill({ status: 409, json: { detail: 'Broken on purpose' } }))
    /** Change something on the server without this page hearing of it. */
    const behind = (method, url, body) => page.evaluate(async ([m, u, b]) => {
      const response = await fetch(u, { method: m, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) })
      if (!response.ok) throw new Error(await response.text())
      return response.json()
    }, [method, url, body])
    const analyseBehind = async (id, options) => {
      let job = await behind('POST', `/api/analyses/${id}/run`, { options })
      while (job.status === 'running') {
        await page.waitForTimeout(100)
        job = await page.evaluate(async (n) => (await fetch(`/api/jobs/${n}`)).json(), job.id)
      }
      assert.equal(job.status, 'done', job.message)
    }
    const shot = async (name) => {
      if (!screenshots) return
      await page.waitForTimeout(400)
      await page.screenshot({ path: join(screenshots, `second-${name}.png`) })
    }
    const step = (text) => console.log(text)

    await folder(join(temporary, 'data'))
    await page.getByRole('button', { name: 'Choose files…' }).click()
    await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
    await dialog.getByRole('button', { name: /^Import \d/ }).click()
    await dialog.waitFor({ state: 'detached' })
    await loaded()

    // Cells in two series are counted and saved once, or saved as every row when asked
    await type('CD3').click()
    await type('Ki67').click({ modifiers: ['Shift'] })
    await loaded()
    await says(/^400 of 400 cells$/)
    let lines = await csv('plotted')
    assert.deepEqual(lines[0], ['Series', 'Row in sample', 'X', 'Y'])
    assert.equal(lines.length, 401)
    assert.equal(new Set(lines.slice(1).map((l) => l[1])).size, 400)
    assert.equal(lines.filter((l) => l[0] === 'A CD3; A Ki67').length, 100)
    assert.equal((await csv('rows')).length, 501)
    await choose('Colour by', 'Point density')
    await pane.locator('.legend .bar b', { hasText: 'percentile within each sample and cell type' }).waitFor()
    // A cell in two series has two densities, so neither is given as the only one
    lines = await csv('plotted')
    assert.match(lines[0].at(-1), /blank for cells in several series/)
    assert.deepEqual([lines.filter((l) => l.at(-1) === '').length, lines.length], [100, 401])
    assert.equal((await csv('rows')).filter((l) => l.at(-1) === 'Yes' && l.at(-2) === '').length, 0)
    await type('Ki67').click({ modifiers: ['Shift'] })
    await type('CD3').click()
    await loaded()
    await open('Scales')
    await choose('Vertical axis', 'Low')
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).check()
    await says('200 cells. 200 have no value')
    assert.equal((await csv('plotted')).length, 201)
    lines = await csv('rows')
    assert.equal(lines.length, 401)
    assert.equal(lines.filter((l) => l.at(-1) === 'No').length, 200)
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).uncheck()

    // A histogram does not use the vertical axis, and leaves out what is beyond its limits
    await choose('Vertical axis', 'Gap')
    await says('320 cells. 80 have no value')
    await pane.getByLabel('Draw as').selectOption({ label: 'Histogram' })
    await says(/^400 cells$/)
    await pane.getByLabel('Horizontal to').fill('9')
    await says('200 cells. 200 are outside the limits')
    await pane.getByLabel('Horizontal to').fill('')
    // 0.2 is not exact, but typing it still includes the cells at 0.2
    await choose('Horizontal axis', 'Tenth')
    await pane.getByLabel('Horizontal from').fill('0')
    await pane.getByLabel('Horizontal to').fill('0.2')
    await says('300 cells. 100 are outside the limits')
    assert.equal((await csv('plotted')).length, 301)
    // The highest value is 0.3, which leaves no width for a scale
    await pane.getByLabel('Horizontal to').fill('')
    await pane.getByLabel('Horizontal from').fill('0.3')
    await says('100 cells. 300 are outside the limits')
    assert.equal((await csv('plotted')).length, 101)
    await pane.getByLabel('Horizontal from').fill('0.31')
    await says(/\b400 are outside the limits/)
    // A limit that is not a number stays to be corrected, and nothing is saved until then
    const from = pane.getByLabel('Horizontal from')
    await from.fill('0,2')
    await from.blur()
    await pane.getByText('Horizontal from should be a number').waitFor()
    assert.equal(await from.inputValue(), '0,2')
    assert.ok(await pane.getByLabel('Save as CSV').isDisabled())
    await from.fill('0.31')
    await pane.getByLabel('Horizontal to').fill('0.1')
    await pane.getByText('From is more than To, so no cells are within the limits').waitFor()
    await choose('Horizontal axis', 'X')
    await pane.getByLabel('Draw as').selectOption({ label: 'Points' })
    await choose('Vertical axis', 'Y')
    step('counts and files agree')

    // The sides of a cell type have to be channels
    await choose('Horizontal axis', 'Ki67')
    await pane.getByText('choose a channel for each axis').waitFor()
    assert.ok(await button('Draw outline').isDisabled() && await button('Draw rectangle').isDisabled())
    await choose('Horizontal axis', 'X')
    assert.ok(await button('Draw rectangle').isEnabled())

    // A saved picture explains both the gradient and the series with one colour
    await sample('B').check()
    await loaded()
    await choose('Colour by', 'Marker')
    await open('Appearance')
    await pane.getByLabel('Colour of B', { exact: true }).fill('#ff0000')
    await page.evaluate(() => {
      window.written = []
      const { fillText } = CanvasRenderingContext2D.prototype
      CanvasRenderingContext2D.prototype.fillText = function (text, ...rest) { window.written.push(text); fillText.call(this, text, ...rest) }
    })
    const picture = page.waitForEvent('download')
    await pane.getByLabel('Save picture').selectOption('PNG')
    const saved = join(screenshots ?? temporary, 'second-picture.png')
    await (await picture).saveAs(saved)
    // Only B is in this part, and its colour was changed just before saving. Elsewhere, low values are blue.
    const shades = await page.evaluate(async (bytes) => {
      const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)]))
      const [x, y, w, h] = [0.76, 0.5, 0.12, 0.42].map((v, i) => Math.round(v * (i % 2 ? bitmap.height : bitmap.width)))
      const context = new OffscreenCanvas(w, h).getContext('2d')
      context.drawImage(bitmap, -x, -y)
      const { data } = context.getImageData(0, 0, w, h)
      let [cool, warm] = [0, 0]
      for (let i = 0; i < data.length; i += 4) {
        if (data[i + 2] > data[i] + 30) cool++
        if (data[i] > data[i + 2] + 30) warm++
      }
      return { cool, warm }
    }, [...await readFile(saved)])
    assert.ok(shades.warm > 20 && !shades.cool, `B should be red: ${JSON.stringify(shades)}`)
    const written = await page.evaluate(() => window.written)
    assert.ok(written.includes('Marker') && written.includes('B') && written.includes('400'), `${written}`)
    await pane.getByRole('button', { name: 'Reset the colour of B' }).click()
    await sample('B').uncheck()
    await loaded()
    step('saved pictures have the whole key')

    // Details stay with the cell that was clicked, whatever the slice shows
    await pane.getByLabel('Size of A').fill('40')
    await pane.getByLabel('Show a slice of').selectOption({ label: 'X' })
    await loaded()
    const details = pane.locator('.picked')
    // Slow computers can lose a click.
    for (let i = 0; i < 10 && !await details.count(); i++) {
      await click(0.35, 0.85)
      await page.waitForTimeout(500)
    }
    const before = await details.innerText()
    await pane.getByRole('textbox', { name: 'Thickness of the slice' }).fill('3')
    await says(/^(40|60|80) cells$/)
    assert.equal(await details.innerText(), before)

    // Saving a gate waits for its count, and always says that a slice is ignored
    const counted = await hold('**/gate-preview')
    await rectangle()
    assert.ok(await button('Save…').isDisabled())
    await counted()
    await says('%')
    await button('Save…').click()
    await dialog.getByText('The slice is ignored').waitFor()
    await shot('1-ignored')
    await page.keyboard.press('Escape')
    await button('Cancel').click()
    await fail('**/gate-preview')
    await rectangle()
    await button('Save…').click()
    await dialog.getByText('could not count the cells').waitFor()
    await dialog.getByRole('textbox', { name: 'Name', exact: true }).fill('Unknown')
    assert.ok(await dialog.getByRole('button', { name: 'Save' }).isDisabled())
    await dialog.getByRole('checkbox', { name: 'Save it anyway' }).check()
    assert.ok(await dialog.getByRole('button', { name: 'Save' }).isEnabled())
    await page.keyboard.press('Escape')
    await button('Cancel').click()
    await page.unroute('**/gate-preview')
    await pane.getByLabel('Show a slice of').selectOption({ label: 'Nothing' })
    await loaded()
    step('gates say what they leave out')

    // Nothing can be drawn or saved from a picture of something else
    const arrive = await hold('**/points')
    await sample('C').check()
    await sample('A').uncheck()
    await says('Updating…')
    await pane.getByText('Updating the plot…').waitFor()
    for (const name of ['Draw outline', 'Draw rectangle']) assert.ok(await button(name).isDisabled(), name)
    for (const name of ['Save picture', 'Save as CSV']) assert.ok(await pane.getByLabel(name).isDisabled(), name)
    await shot('2-updating')
    await arrive()
    await loaded()
    assert.ok(await button('Draw rectangle').isEnabled())
    await fail('**/points')
    await sample('B').check()
    await says('Not updated')
    assert.ok(await pane.getByLabel('Save as CSV').isDisabled() && await button('Draw outline').isDisabled())
    await page.unroute('**/points')
    await sample('B').uncheck()
    await loaded()
    step('old pictures cannot be used')

    // Whatever is being drawn stops when its samples, axes or workspace change
    await gate('Probe')
    await rectangle()
    await sample('B').check()
    await warns('stopped drawing, because the samples on the plot changed. Nothing was saved')
    await button('Draw rectangle').waitFor()
    await sample('B').uncheck()
    await loaded()
    await choose('Vertical axis', 'Marker')
    await gate('Marked')
    await change('Marked', 'Adjust the gate')
    await says('%')
    const contents = page.getByRole('button', { name: 'Samples…' })
    await contents.click()
    answer = 'Renamed'
    await page.getByRole('button', { name: 'Marker ✎' }).click()
    await page.getByRole('button', { name: 'Renamed ✎' }).waitFor()
    answer = true
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await warns('stopped adjusting Marked, because')
    await button('Draw rectangle').waitFor()
    await choose('Vertical axis', 'Y')
    // Changes to other things do not matter here, so carry on.
    await open('Surfaces, drawings and images')
    await button('Type spots…').click()
    await dialog.getByRole('textbox', { name: 'Positions' }).fill('0, 0, 0')
    await named('Origin')
    assert.deepEqual(bodies('PUT /api/drawings/Origin').at(-1).parts, [[[0, 0, 0]]])
    await loaded()
    await rectangle()
    await says('%')
    await pane.getByLabel('Colour of Origin').fill('#00aa00')
    await page.waitForResponse((r) => r.request().method() === 'PUT')
    await loaded()
    await says('%')
    await contents.click()
    await dialog.getByLabel('Group of A').fill('2')
    const grouped = page.waitForResponse((r) => r.request().method() === 'PATCH')
    await dialog.getByLabel('Group of A').press('Enter')
    await grouped
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await loaded()
    await says('%')
    // If this page has not heard of a change, saving is refused. The outline is still good, so it can go on.
    await behind('PATCH', '/api/samples/0', { group: 3 })
    await button('Save…').click()
    await dialog.getByRole('textbox', { name: 'Name', exact: true }).fill('Late')
    await dialog.getByRole('button', { name: 'Save' }).click()
    await dialog.waitFor({ state: 'detached' })
    await warns('changed since this was shown')
    await loaded()
    await says('%')
    await button('Save…').click()
    await named('Late')
    await type('Late').waitFor()
    // Here the cells moved, and the gate with them, so the old corners would be wrong.
    await loaded()
    await change('Late', 'Adjust the gate')
    await says('%')
    const { samples: open_ } = await page.evaluate(async () => (await fetch('/api/project')).json())
    const shown = open_.find((s) => s.gates.some((g) => g.path.at(-1) === 'Late'))
    await analyseBehind('manage.move', { samples: [shown.id], x: 100 })
    await button('Save…').click()
    await dialog.getByRole('button', { name: 'Save' }).click()
    await dialog.waitFor({ state: 'detached' })
    await warns('stopped adjusting Late, because Late changed')
    await loaded()
    assert.equal(Number((await type('Late').innerText()).split('\n').at(-1)), shown.gates.find((g) => g.path.at(-1) === 'Late').count)

    // The same samples in another order do not matter. Removing one does not turn the change on another
    await sample('A').check()
    await sample('C').check()
    await loaded()
    await rectangle()
    await says('%')
    await contents.click()
    const moved = page.waitForResponse('**/api/samples/order**')
    await dialog.getByRole('button', { name: 'Move C up' }).click()
    await moved
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await loaded()
    await says('%')
    await button('Cancel').click()
    await sample('A').uncheck()
    await loaded()
    await change('Probe', 'Adjust the gate')
    await says('%')
    await contents.click()
    await page.getByRole('button', { name: 'Remove C from the workspace' }).click()
    await page.getByRole('button', { name: 'Remove C from the workspace' }).waitFor({ state: 'detached' })
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await warns('stopped adjusting Probe, because the samples on the plot changed')
    assert.equal(await button('Save…').count(), 0)
    assert.equal(bodies('POST /api/gates').length, 5)
    await loaded()
    step('changes underneath stop a drawing')

    // Drawings for distances use plain axes
    const log = pane.getByRole('checkbox', { name: 'Horizontal log scale' })
    await log.check()
    await button('Draw outlines').click()
    await loaded()
    assert.ok(!await log.isChecked() && await log.isDisabled())
    await pane.getByText('Distances are measured in straight lines').waitFor()
    for (const [x, y] of [[0.3, 0.3], [0.6, 0.3], [0.5, 0.6]]) await click(x, y)
    await button('Save…').click()
    await named('Follicle')
    await loaded()
    await log.check()
    await button('Edit Follicle').click()
    assert.ok(!await log.isChecked())
    await button('Cancel').click()
    await log.uncheck()

    // Cell types that only one sample has
    await sample('A').check()
    await sample('B').uncheck()
    await loaded()
    await type('CD3').click()
    await loaded()
    await gate('Subset')
    // Only the second sample has this one, but it still belongs under CD3
    await sample('B').check()
    await sample('A').uncheck()
    await loaded()
    await gate('Inner')
    await sample('A').check()
    await sample('B').uncheck()
    await loaded()
    const inside = Number((await type('Subset').innerText()).split('\n').at(-1))
    await contents.click()
    const line = await dialog.locator('table.numbers tr', { hasText: 'Subset' }).locator('td').allInnerTexts()
    assert.match(line[0], /in 1 of 2 samples/)
    const order = (await dialog.locator('table.numbers tbody td:first-child').allInnerTexts()).map((t) => t.split(/\s/)[0])
    assert.deepEqual(order.slice(order.indexOf('CD3'), order.indexOf('CD3') + 3), ['CD3', 'Subset', 'Inner'])
    assert.deepEqual(line.slice(1), [String(inside), (inside / 4).toFixed(1), String(inside), '–'])
    await shot('3-contents')
    const units = dialog.getByLabel('Micrometres in one unit of A')
    assert.equal(await units.inputValue(), '1')
    await units.fill('0.5')
    await units.press('Enter')
    await page.waitForFunction(() => document.querySelector('[aria-label="Micrometres in one unit of A"]').value === '0.5')
    await units.fill('0')
    await units.press('Enter')
    await dialog.getByText('should be a number more than zero').waitFor()
    assert.equal(await units.inputValue(), '0')
    await units.fill('0.5')
    await units.press('Enter')
    await page.waitForFunction(() => !document.querySelector('[aria-label="Micrometres in one unit of A"][aria-invalid]'))
    assert.deepEqual(bodies('PATCH /api/samples/0').filter((b) => 'microns' in b).map((b) => b.microns), [0.5])
    // Nothing is removed from a page that has not heard of a change, until people look and choose again
    await behind('PATCH', '/api/samples/1', { annotation: 7 })
    const origin = dialog.getByRole('button', { name: 'Origin ✕' })
    await origin.click()
    await dialog.getByRole('alert').filter({ hasText: 'changed since this was shown' }).waitFor()
    assert.ok(await origin.isVisible())
    assert.equal(await dialog.getByLabel('Value of B').inputValue(), '7')
    await origin.click()
    await origin.waitFor({ state: 'detached' })
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await sample('B').check()
    await loaded()
    answer = false
    await change('CD3', 'Remove…')
    answer = true
    assert.match(questions.at(-1), /Remove CD3 from 2 samples.*Subset \(only in A\)/)
    step('missing cell types are not zeros')

    // Settings belong to the result they made, and a blank number is not run
    const scan = async (radius, chosen) => {
      const fields = await form('Neighbourhoods and regions', 'Make neighbourhoods')
      for (const name of ['A', 'B']) await fields.getByRole('checkbox', { name, exact: true }).setChecked(name === chosen)
      const box = fields.getByRole('textbox', { name: 'Radius' })
      await box.fill('')
      await button('Run').click()
      await fields.getByText('Enter a number for Radius').waitFor()
      await box.fill('3')
      await box.fill('12,5')
      await box.press('Enter')
      await fields.getByText('Radius has something that is not a number').waitFor()
      assert.equal(await box.inputValue(), '12,5')
      await box.fill(radius)
      await button('Run').click()
    }
    const jobs = []
    page.on('response', (r) => r.url().endsWith('/run') && jobs.push(r.json()))
    // News that the first has finished arrives after the second.
    let tell
    const told = new Promise((resolve) => { tell = resolve })
    await page.route('**/api/jobs/*', async (route) => {
      const response = await route.fetch()
      const job = await response.json()
      if (job.id === (await jobs[0]).id && job.status !== 'running') await told
      await route.fulfill({ response })
    })
    await scan('2', 'A')
    await pane.locator('.running').waitFor()
    // The server may still be busy with the first.
    for (let i = 0; ; i++) {
      await scan('4', 'B')
      const refused = pane.getByText('is still running', { exact: false })
      await pane.locator('.results').or(refused).first().waitFor({ timeout: 60_000 })
      if (!await refused.count()) break
      assert.ok(i < 20, 'the first analysis should finish')
      await page.getByRole('button', { name: 'Close Make neighbourhoods' }).last().click()
      await page.waitForTimeout(500)
    }
    tell()
    await page.getByRole('tab', { name: 'Make neighbourhoods' }).first().click()
    await finished()
    await page.unroute('**/api/jobs/*')
    await button('Change settings').click()
    assert.equal(await pane.getByRole('textbox', { name: 'Radius' }).inputValue(), '2')
    step('results keep their own settings')

    // Neighbourhoods show the average of the cells inside, and say so
    await look('Plot 1')
    await choose('Rows to plot', 'Raster neighbourhoods')
    await pane.getByText('These samples have different radii: 2, 4').waitFor()
    await choose('Colour by', 'Renamed (average per cell)')
    await pane.locator('.legend .bar b', { hasText: 'Renamed (average per cell)' }).waitFor()
    const [top] = await pane.locator('.legend .bar span').allInnerTexts()
    assert.ok(Number(top) <= 400, `${top} should be an average`)
    await choose('Vertical axis', 'Cells per neighbourhood')
    await choose('Vertical axis', 'Renamed (average per cell)')
    assert.equal(await pane.locator('.axes .name').last().textContent(), 'Renamed (average per cell)')
    assert.ok((await csv('rows'))[0].includes('Renamed (average per cell)'))
    await shot('4-neighbourhoods')

    // Making regions again takes them from samples that are not on the plot, so say which
    await gate('Dense')
    await sample('B').uncheck()
    await loaded()
    await rectangle()
    await says('%')
    await button('Save…').click()
    answer = false
    await dialog.getByRole('textbox', { name: 'Name', exact: true }).fill('Dense')
    await dialog.getByRole('button', { name: 'Save' }).click()
    await page.waitForTimeout(200)
    answer = true
    assert.match(questions.at(-1), /^Replace Dense\? It will also be removed from B, which is not on this plot/)
    await page.keyboard.press('Escape')
    await button('Cancel').click()

    // One name for a channel of cells in A and one of neighbourhoods in B would mix averages with totals
    await analyseBehind('manage.equation', { samples: [1], data: 'raster', name: 'Extra', equation: '[Renamed] * 1' })
    await analyseBehind('manage.equation', { samples: [0], data: 'cells', name: 'Extra', equation: '[Renamed] * 1' })
    await contents.click()
    await dialog.getByLabel('Group of B').fill('4')
    await dialog.getByLabel('Group of B').press('Enter')
    await dialog.getByRole('button', { name: 'Extra ✎' }).waitFor()
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    const offers = () => pane.getByLabel('Colour by').locator('option').allInnerTexts()
    await loaded()
    assert.ok((await offers()).includes('Extra (average per cell)'))
    await sample('B').check()
    await loaded()
    await pane.getByText('Extra cannot be used for these samples together').waitFor()
    assert.ok(!(await offers()).some((name) => name.startsWith('Extra')))

    // The numbers of regions mean something else once their order changes
    const annotate = (groups) => analyseBehind('neighbourhoods.annotate', {
      model: 'Dense', name: 'Pair', replace: true,
      groups: groups.map((name) => ({ name, regions: '1', colour: '#ff0000' })),
    })
    /** Let this page find out that it is behind, by refusing a change. */
    const hear = async () => {
      await contents.click()
      const box = dialog.getByLabel('Group of A')
      await box.fill(String(Number(await box.inputValue()) + 1))
      await box.press('Enter')
      await dialog.getByRole('alert').filter({ hasText: 'changed since this was shown' }).waitFor()
      await page.getByRole('button', { name: 'Close', exact: true }).click()
    }
    await annotate(['One', 'Two'])
    await hear()
    const types = await form('Cell types and channels', 'Make cell types from clusters or regions')
    await types.getByLabel('Model', { exact: true }).selectOption('Pair')
    await types.getByLabel('Name 1').fill('Alpha')
    await annotate(['Two', 'One'])
    await hear()
    await types.getByText('Now: 1 Two, 2 One').waitFor()
    assert.equal(await types.getByLabel('Name 1').inputValue(), 'Alpha')
    assert.ok(await button('Run').isDisabled())
    await shot('5-regions')
    await button('Start again from the current regions').click()
    assert.equal(await types.getByLabel('Name 1').inputValue(), 'Two')
    await fail('**/run')
    await button('Run').click()
    await types.getByText('Broken on purpose').waitFor()
    assert.deepEqual(bodies('POST /api/analyses/neighbourhoods.cell_types_from_clusters/run').at(-1).options.names, ['Two', 'One'])

    // Making regions again asks before taking them from other samples, and ignores what it cannot use
    const cluster = await form('Neighbourhoods and regions', 'Find regions or clusters')
    const uses = (name) => cluster.getByRole('group', { name: 'Samples' }).getByRole('checkbox', { name, exact: true })
    const clusters = () => bodies('POST /api/analyses/neighbourhoods.cluster/run')
    await uses('B').uncheck()
    await cluster.getByRole('checkbox', { name: 'Extra', exact: true }).check()
    await cluster.getByLabel('Weight of Extra').fill('0,5')
    await cluster.getByRole('textbox', { name: 'Name for the result' }).fill('Dense')
    await cluster.getByRole('checkbox', { name: /^Replace/ }).check()
    await button('Run').click()
    await cluster.getByText('has something that is not a number').waitFor()
    await uses('B').check()
    await button('Run').click()
    await cluster.getByText('Broken on purpose').waitFor()
    assert.deepEqual([clusters().length, clusters()[0].options.channels], [1, []])
    await uses('B').uncheck()
    assert.equal(await cluster.getByLabel('Weight of Extra').inputValue(), '0,5')
    await cluster.getByLabel('Weight of Extra').fill('0.5')
    answer = false
    await button('Run').click()
    await page.waitForTimeout(200)
    answer = true
    assert.match(questions.at(-1), /^Replace Dense\? It will also be removed from B, which is not part of this/)
    assert.equal(clusters().length, 1)

    // Losing every cell type at the centres does not turn into using every cell
    const centred = await form('Neighbourhoods and regions', 'Make neighbourhoods')
    await centred.getByRole('checkbox', { name: 'A', exact: true }).check()
    await centred.getByRole('checkbox', { name: 'B', exact: true }).uncheck()
    await centred.getByLabel('Positions').selectOption('Centred on cells')
    await centred.getByRole('checkbox', { name: 'Subset', exact: true }).check()
    await behind('POST', '/api/gates/rename', { samples: [0], path: ['CD3', 'Subset'], name: 'Part' })
    await hear()
    const scans = () => bodies('POST /api/analyses/neighbourhoods.neighbourhoods/run')
    const earlier = scans().length
    await button('Run').click()
    await centred.getByText('Everything chosen for Cells at the centres is gone').waitFor()
    assert.equal(scans().length, earlier)
    await centred.getByRole('checkbox', { name: 'Use every cell' }).check()
    await button('Run').click()
    await centred.getByText('Broken on purpose').waitFor()
    assert.deepEqual(scans().at(-1).options.centres, [])
    // It still means every cell if the cell type comes back
    await behind('POST', '/api/gates/rename', { samples: [0], path: ['CD3', 'Part'], name: 'Subset' })
    await hear()
    assert.equal(await centred.getByRole('checkbox', { name: 'Subset', exact: true }).isChecked(), false)
    await page.unroute('**/run')

    // Regions that no longer match their measurements say so, and are not used again
    await page.route('**/api/samples/0', async (route) => {
      const response = await route.fetch()
      const project = await response.json()
      project.models.find((m) => m.name === 'Dense').outdated = 'its totals may be wrong'
      await route.fulfill({ response, json: project })
    })
    await contents.click()
    await dialog.getByLabel('Value of A').fill('3')
    await dialog.getByLabel('Value of A').press('Enter')
    await dialog.locator('summary', { hasText: 'Dense: ' }).click()
    await dialog.getByText('Dense is out of date: its totals may be wrong').waitFor()
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await page.unroute('**/api/samples/0')
    const reuse = await form('Neighbourhoods and regions', 'Use earlier regions on other samples')
    await reuse.getByText('Dense is out of date').waitFor()
    assert.ok(await reuse.locator('option[value=Dense]').isDisabled())
    step('forms notice what has changed')

    // When the numbers of regions mean other cells, people look at them again, but not once they are as they were
    await analyseBehind('neighbourhoods.cluster', {
      samples: [0], name: 'Halves', data: 'cells', channels: [{ name: 'Low' }],
      algorithm: 'k-means', number: 'Choose myself', n_clusters: 2,
    })
    const classes = (names, order) => analyseBehind('neighbourhoods.annotate', {
      model: 'Halves', name: 'Classes', replace: true,
      groups: names.map((name, i) => ({ name, regions: String(order[i]), colour: '#ff0000' })),
    })
    await classes(['Lower', 'Higher'], [1, 2])
    await hear()
    await look('Plot 1')
    await sample('B').uncheck()
    await choose('Rows to plot', 'Cells')
    await choose('Only regions from', 'Classes')
    const shownRegions = pane.getByRole('group', { name: 'Regions to plot' })
    const tick = (name) => shownRegions.getByRole('checkbox', { name, exact: true })
    await tick('Lower').check()
    await loaded()
    const rowsOf = (table) => table.slice(1).map((l) => l[1]).toSorted()
    const lower = rowsOf(await csv('plotted'))
    assert.ok(lower.length > 0 && lower.length < 400)
    await classes(['Higher', 'Lower'], [2, 1])
    await pane.getByLabel('Save as CSV').selectOption('plotted')
    await warns('Nothing was saved, because')
    await pane.getByText('The regions of Classes have changed since you chose the regions to plot').waitFor()
    await classes(['Lower', 'Higher'], [1, 2])
    await hear()
    await choose('Vertical axis', 'Tenth')
    assert.deepEqual([await tick('Lower').isChecked(), await tick('Higher').isChecked()], [true, false])
    assert.deepEqual(rowsOf(await csv('plotted')), lower)
    await classes(['Same', 'Same'], [2, 1])
    await pane.getByLabel('Vertical axis').selectOption({ label: 'Y' })
    await pane.getByRole('alert').filter({ hasText: 'The regions to plot may now mean something else' }).waitFor()
    assert.ok(await pane.getByLabel('Save as CSV').isDisabled())
    await choose('Only regions from', 'Everything')
    step('plots keep to the regions that were chosen')

    // Every kind of region number is checked
    await classes(['Lower', 'Higher'], [1, 2])
    await hear()
    const share = await form('Statistics', 'Region prevalence against sample values')
    await share.getByLabel('Model', { exact: true }).selectOption('Classes')
    await share.getByLabel('Divide by these regions').fill('1')
    await classes(['Higher', 'Lower'], [2, 1])
    await hear()
    await share.getByText('Now: 1 Higher, 2 Lower').waitFor()
    await button('Start again from the current regions').click()
    assert.equal(await share.getByLabel('Divide by these regions').inputValue(), '')

    // An analysis carries on after a change to something else, but not to what it uses
    const again = await form('Neighbourhoods and regions', 'Make neighbourhoods')
    await again.getByRole('checkbox', { name: 'A', exact: true }).check()
    await again.getByRole('checkbox', { name: 'B', exact: true }).uncheck()
    await again.getByLabel('Radius').fill('3')
    await behind('PATCH', '/api/samples/0', { annotation: 8 })
    const tried = scans().length
    await button('Run').click()
    await again.getByText('Nothing was run, because the value of A changed from 3 to 8 since this was shown').waitFor()
    assert.equal(await again.getByLabel('Radius').inputValue(), '3')
    await behind('PATCH', '/api/samples/1', { annotation: 8 })
    await button('Run').click()
    await finished()
    assert.equal(scans().length, tried + 3)

    // The question about replacing regions is asked again if they are now in another sample
    const redo = await form('Neighbourhoods and regions', 'Find regions or clusters')
    await redo.getByRole('group', { name: 'Samples' }).getByRole('checkbox', { name: 'B', exact: true }).uncheck()
    await redo.getByRole('group', { name: 'Samples' }).getByRole('checkbox', { name: 'A', exact: true }).check()
    await redo.getByRole('textbox', { name: 'Name for the result' }).fill('Halves')
    await redo.getByRole('checkbox', { name: /^Replace/ }).check()
    await redo.getByLabel('Method').selectOption('k-means')
    await redo.getByLabel('How many regions').selectOption('Choose myself')
    await redo.getByLabel('Number of regions').fill('')
    await redo.getByLabel('Method').selectOption('DBSCAN')
    assert.equal(await redo.getByLabel('Number of regions').count(), 0)
    await analyseBehind('neighbourhoods.apply_model', { model: 'Halves', samples: [1] })
    answer = false
    const before_ = questions.length
    await button('Run').click()
    for (let i = 0; questions.length === before_; i++) { assert.ok(i < 100); await page.waitForTimeout(50) }
    answer = true
    assert.match(questions.at(-1), /^Replace Halves\? It will also be removed from B/)
    assert.ok(!('n_clusters' in clusters().at(-1).options))
    step('analyses notice changes made elsewhere')

    // Closing a window does not hide a change that was refused
    await contents.click()
    const unit = dialog.getByLabel('Micrometres in one unit of A')
    await behind('PATCH', '/api/samples/1', { annotation: 9 })
    await unit.fill('0.7')
    await page.keyboard.press('Escape')
    await dialog.getByRole('alert').filter({ hasText: 'µm per unit of A was not changed' }).waitFor()
    assert.equal(await unit.inputValue(), '0.7')
    answer = false
    await page.keyboard.press('Escape')
    await page.waitForTimeout(200)
    assert.match(questions.at(-1), /Close anyway/)
    answer = true
    await unit.press('Enter')
    await page.waitForFunction(() => !document.querySelector('[aria-label="Micrometres in one unit of A"][aria-invalid]'))
    const { length: asked_ } = questions
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'detached' })
    assert.equal(questions.length, asked_)
    assert.equal((await page.evaluate(async () => (await fetch('/api/project')).json())).samples.find((s) => s.name === 'A').microns, 0.7)

    // Spots that somebody else moved are shown before they are replaced
    await look('Plot 1')
    await button('Type spots…').click()
    await dialog.getByRole('textbox', { name: 'Positions' }).fill('0, 0')
    await named('Centre')
    await loaded()
    await button('Edit Centre').click()
    await dialog.getByRole('textbox', { name: 'Positions' }).fill('1, 0')
    await behind('PUT', '/api/drawings/Centre', { kind: 'spots', parts: [[[7, 0]]], colour: '' })
    await dialog.getByRole('button', { name: 'Save' }).click()
    await dialog.getByText('Somebody changed Centre').waitFor()
    assert.ok(await dialog.getByRole('button', { name: 'Save' }).isDisabled())
    assert.equal(await dialog.getByRole('textbox', { name: 'Positions' }).inputValue(), '1, 0')
    await shot('6-spots')
    await dialog.getByRole('button', { name: 'Use these instead' }).click()
    assert.equal(await dialog.getByRole('textbox', { name: 'Positions' }).inputValue(), '7, 0')
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'detached' })
    step('nothing typed is lost or saved over')

    // Whole tables stay with a result after CytoMAP has forgotten it
    const summary = await form('Statistics', 'Compare channels between cell types')
    for (const name of ['Cell types', 'Channels']) {
      const all = summary.getByRole('group', { name }).getByRole('checkbox', { name: 'All', exact: true })
      if (await all.count()) await all.check()
    }
    await button('Run').click()
    await finished()
    const link = pane.locator('.results a[href^="blob:"]').first()
    await link.waitFor({ state: 'attached' })
    await fail('**/tables/**')
    const table = page.waitForEvent('download')
    await link.click()
    assert.match((await table).suggestedFilename(), /\.csv$/)
    assert.ok((await readFile(await (await table).path(), 'utf8')).split('\n').length > 5)
    step('neighbourhoods and tables are right')

    // The samples behind a result are not swapped for others
    await contents.click()
    await page.getByRole('button', { name: 'Remove B from the workspace' }).click()
    await page.getByRole('button', { name: 'Remove B from the workspace' }).waitFor({ state: 'detached' })
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    await page.getByRole('tab', { name: 'Make neighbourhoods' }).nth(1).click()
    await button('Change settings').click()
    await pane.getByText('B was used for this result, but is no longer in the workspace').waitFor()
    assert.equal(await pane.getByRole('group', { name: 'Samples' }).getByRole('checkbox', { checked: true }).count(), 0)
    const runs = bodies('POST /api/analyses/neighbourhoods.neighbourhoods/run').length
    await button('Run').click()
    await pane.getByText('Choose at least one sample').waitFor()
    assert.equal(bodies('POST /api/analyses/neighbourhoods.neighbourhoods/run').length, runs)
    // Changes made quickly in a row each follow the one before
    await contents.click()
    const sorted = () => sent.filter(([name]) => name === 'POST /api/samples/order')
    const [already, { revision }] = [sorted().length, await page.evaluate(async () => (await fetch('/api/project')).json())]
    await dialog.getByRole('button', { name: 'Sort by group' }).evaluate((b) => { b.click(); b.click() })
    for (let i = 0; sorted().length < already + 2; i++) { assert.ok(i < 100); await page.waitForTimeout(50) }
    await (await sorted().at(-1)[1].response()).finished()
    assert.deepEqual(sorted().slice(already).map(([, r]) => new URL(r.url()).search), [`?revision=${revision}`, `?revision=${revision + 1}`])
    assert.equal(await dialog.getByRole('alert').count(), 0)
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    step('settings keep their samples')

    // Saving over something asks first, and only offers to replace it when that would work
    let refusal = { detail: 'study.cytomap was changed by somebody else', can_replace: true }
    await page.route('**/api/project/save', (route) =>
      (route.request().postDataJSON().overwrite ? route.continue() : route.fulfill({ status: 409, json: refusal })))
    await folder(temporary)
    const save = async () => {
      await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
      await dialog.getByRole('textbox', { name: 'File name' }).fill('study')
      await dialog.getByRole('button', { name: 'Save' }).click()
    }
    await save()
    await dialog.waitFor({ state: 'detached' })
    assert.equal(questions.at(-1), 'study.cytomap was changed by somebody else. Replace it?')
    assert.equal(typeof bodies('POST /api/project/save').at(-1).revision, 'number')
    refusal = { detail: 'Another workspace has been opened since', can_replace: false }
    const asked = questions.length
    await save()
    await dialog.getByText('Another workspace has been opened since').waitFor()
    assert.equal(questions.length, asked)
    await page.keyboard.press('Escape')
    await page.unroute('**/api/project/save')

    // Opening another workspace loses only changes that were on screen
    await behind('PATCH', '/api/samples/0', { annotation: 10 })
    await page.getByRole('button', { name: 'Open…' }).click()
    await page.getByRole('button', { name: /^study\.cytomap/ }).click()
    await page.getByRole('button', { name: 'Open instead' }).click()
    await dialog.getByRole('alert').filter({ hasText: 'Nothing was opened, because the value of A changed' }).waitFor()
    assert.equal((await page.evaluate(async () => (await fetch('/api/project')).json())).samples[0].annotation, 10)
    await page.getByRole('button', { name: 'Open instead' }).click()
    await dialog.waitFor({ state: 'detached' })
    assert.match(questions.at(-1), /unsaved changes will be lost/)
    step('saving and opening ask before replacing')
  }, { expected: /409/ })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
