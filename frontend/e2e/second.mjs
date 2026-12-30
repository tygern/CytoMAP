// Check that nothing is saved, drawn or labelled wrongly while things change: node e2e/second.mjs [SCREENSHOT_FOLDER]
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { withApp } from './app.mjs'

const screenshots = process.argv[2]
const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))

// Every sample has 400 cells of CD3, and 100 of them are also Ki67. A fifth of all cells have no Gap.
const row = (offset) => (i) => `${(i % 20) + offset},${Math.floor(i / 20)},${i + 1},${i % 5 ? i + 1 : ''},${i % 2 ? 0 : i + 1}`
for (const [sample, offset] of [['A', 0], ['B', 5], ['C', 10]]) {
  await mkdir(join(temporary, 'data', sample), { recursive: true })
  for (const [type, number] of [['CD3', 400], ['Ki67', 100]]) {
    const rows = Array.from({ length: number }, (_, i) => row(offset)(i)).join('\n')
    await writeFile(join(temporary, 'data', sample, `export_${type}.csv`), `Position X,Position Y,Marker,Gap,Low\n${rows}\n`)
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
    await pane.getByLabel('Draw as').selectOption({ label: 'Points' })
    await choose('Vertical axis', 'Y')
    step('counts and files agree')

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
    // Only the look of a drawing changes here, so carry on.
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
    await button('Cancel').click()

    // Removing the sample does not turn the change on another one
    await sample('A').check()
    await sample('C').check()
    await loaded()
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
    assert.equal(bodies('POST /api/gates').length, 2)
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
    const inside = Number((await type('Subset').innerText()).split('\n').at(-1))
    await contents.click()
    const line = await dialog.locator('table.numbers tr', { hasText: 'Subset' }).locator('td').allInnerTexts()
    assert.match(line[0], /in 1 of 2 samples/)
    assert.deepEqual(line.slice(1), [String(inside), (inside / 4).toFixed(1), String(inside), '–'])
    await shot('3-contents')
    const units = dialog.getByLabel('Micrometres in one unit of A')
    assert.equal(await units.inputValue(), '1')
    await units.fill('0.5')
    await units.press('Enter')
    await page.waitForFunction(() => document.querySelector('[aria-label="Micrometres in one unit of A"]').value === '0.5')
    await units.fill('0')
    await units.press('Enter')
    await dialog.getByText('should be more than zero').waitFor()
    assert.equal(await units.inputValue(), '0.5')
    assert.deepEqual(bodies('PATCH /api/samples/0'), [{ microns: 0.5 }])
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
    step('saving asks before replacing')
  }, { expected: /409/ })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
