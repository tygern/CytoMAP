// Check that plots say what is true, and that work is not lost: node e2e/truth.mjs [SCREENSHOT_FOLDER]
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { withApp } from './app.mjs'

const screenshots = process.argv[2]
const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))

// The cell type CD3 shares its name with a channel that is above zero in every cell. Half of Low is zero.
const rows = (offset) => Array.from({ length: 400 }, (_, i) =>
  `${(i % 20) + offset},${Math.floor(i / 20)},${i + 1},${200_000 + i},${i % 2 ? 0 : i + 1}`).join('\n')
for (const sample of ['A', 'B']) {
  await mkdir(join(temporary, 'data', sample), { recursive: true })
  for (const [type, offset] of [['CD3', 0], ['B', 30]]) {
    await writeFile(join(temporary, 'data', sample, `export_${type}.csv`), `Position X,Position Y,CD3,Big,Low\n${rows(offset)}\n`)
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
    const pane = page.locator('.pane:visible')
    const button = (name) => pane.getByRole('button', { name, exact: true })
    const status = pane.getByRole('status')
    const loaded = () => pane.locator('.plot[data-ready]').waitFor()
    const choose = async (label, option) => {
      await pane.getByLabel(label).first().selectOption({ label: option })
      await loaded()
    }
    const says = (text) => status.filter({ hasText: text }).waitFor()
    const shot = async (name) => {
      if (!screenshots) return
      await page.waitForTimeout(400)
      await page.screenshot({ path: join(screenshots, `truth-${name}.png`) })
    }
    const click = async (x, y) => {
      const box = await pane.locator('.canvas').boundingBox()
      await page.mouse.click(box.x + x * box.width, box.y + y * box.height)
    }
    const rectangle = async (...corners) => {
      await button('Draw rectangle').click()
      for (const [x, y] of corners) await click(x, y)
      await says('%')
    }
    const named = async (name) => {
      await page.getByRole('dialog').getByRole('textbox', { name: 'Name', exact: true }).fill(name)
      await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
      await page.getByRole('dialog').waitFor({ state: 'detached' })
    }
    const type = (name) => pane.getByRole('list', { name: 'Cell types' }).getByRole('button', { name: new RegExp(`^${name}\\b`) })
    const change = (name, what) => pane.getByRole('combobox', { name: `Change ${name}` }).selectOption({ label: what })
    const analyse = async (section, title, fill) => {
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      await fill(pane.locator('form.analysis'))
      await button('Run').click()
      await pane.locator('.results, .running [role=alert]').waitFor({ timeout: 60_000 })
      assert.equal(await pane.locator('[role=alert]').count(), 0, `${title} should work`)
    }
    const look = (name) => page.getByRole('tab', { name }).click()
    const folder = (path) => page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), path)
    const step = (text) => console.log(text)

    // Import, leaving the values of samples blank
    await folder(join(temporary, 'data'))
    await page.getByRole('button', { name: 'Choose files…' }).click()
    await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
    const form = page.getByRole('dialog', { name: 'Import CSV files' })
    await form.getByLabel('Group of A').fill('')
    await form.getByRole('button', { name: /^Import \d/ }).click()
    await form.getByText('The group of A should be a whole number').waitFor()
    await form.getByLabel('Group of A').fill('1')
    await form.getByRole('button', { name: /^Import \d/ }).click()
    await form.waitFor({ state: 'detached' })
    await loaded()

    // A cell type and a channel can share a name
    await type('CD3').click()
    await says('400 of 800 cells')
    await choose('Colour by', 'CD3 (cell type)')
    await pane.locator('.legend b', { hasText: 'CD3 (cell type)' }).waitFor()
    await choose('Colour by', 'CD3')
    await pane.locator('.legend .bar span', { hasText: '400' }).waitFor()
    const values = await pane.getByLabel('Colour by').locator('option').evaluateAll((all) => all.map((o) => o.value))
    assert.equal(new Set(values).size, values.length)
    step('names are told apart')

    // Cells in two chosen types are counted once
    await rectangle([0.2, 0.2], [0.5, 0.8])
    await button('Save…').click()
    await named('Part')
    await type('Part').click({ modifiers: ['Shift'] })
    await loaded()
    await says(/^400 of 800 cells$/)
    await type('CD3').click()
    await says(/^800 cells$/)

    // Large numbers on axes, and values that a log axis cannot show
    await choose('Vertical axis', 'Big')
    const labels = () => pane.locator('.axes g text').allTextContents()
    const tall = (await pane.locator('.axes g text[text-anchor=end]').allTextContents()).map(Number)
    assert.ok(tall.length > 3 && new Set(tall).size === tall.length && tall.every((v) => v >= 199_000 && v <= 201_000), `${tall}`)
    const box = await pane.locator('.canvas').boundingBox()
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
    for (let i = 0; i < 6; i++) await page.mouse.wheel(0, -300)
    await page.waitForTimeout(400)
    const near = (await pane.locator('.axes g text[text-anchor=end]').allTextContents()).map(Number)
    assert.ok(near.length > 1 && near.every((v, i) => !i || v > near[i - 1]), `${near} should go up`)
    await pane.locator('summary', { hasText: 'Scales' }).click()
    await choose('Vertical axis', 'Low')
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).check()
    await says('400 cells. 400 have no value to show on these axes')
    await pane.getByLabel('Vertical from').fill('0')
    await pane.getByText('A log scale cannot show zero or less').waitFor()
    assert.ok((await labels()).includes('10') && (await labels()).includes('100'))
    await pane.getByLabel('Vertical from').fill('')
    await shot('1-log')
    step('axes are right')

    // Gates on a log axis keep the corners that were clicked
    await rectangle([0.2, 0.2], [0.6, 0.6])
    const sent = page.waitForRequest((r) => r.url().endsWith('/api/gates'))
    await button('Save…').click()
    await named('Logged')
    const gate = (await sent).postDataJSON()
    assert.deepEqual([gate.log, gate.vertices.length], [[false, true], 4])
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).uncheck()
    await change('Logged', 'Adjust the gate')
    await says('%')
    assert.ok(await pane.getByRole('checkbox', { name: 'Vertical log scale' }).isChecked())
    await page.keyboard.press('Escape')
    await button('Draw rectangle').waitFor()

    // The count follows the cell type, and tells people about cells out of sight
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).uncheck()
    await choose('Vertical axis', 'Y')
    assert.ok(await pane.getByRole('checkbox', { name: 'Same scale on each axis' }).isChecked())
    if (await type('Logged').getAttribute('aria-pressed') === 'true') await type('Logged').click()
    await loaded()
    await rectangle([0.07, 0.03], [0.98, 0.9])
    await says('of 800 cells')
    await type('B').click()
    await says('400 of 400 cells')
    await type('B').click()
    await says('of 800 cells')
    await pane.getByLabel('Show a slice of').selectOption({ label: 'X' })
    await pane.getByRole('textbox', { name: 'Thickness of the slice' }).fill('10')
    await status.filter({ hasText: /Includes \d+ cells that are not shown/ }).waitFor()
    await shot('2-slice')
    await button('Cancel').click()
    await pane.getByLabel('Show a slice of').selectOption({ label: 'Nothing' })
    await loaded()
    step('gates are right')

    // A gate drawn differently in another sample is left alone
    const samples = pane.getByRole('group', { name: 'Samples to plot' })
    await samples.getByRole('checkbox', { name: 'B' }).check()
    await samples.getByRole('checkbox', { name: 'A', exact: true }).uncheck()
    await loaded()
    await rectangle([0.3, 0.3], [0.6, 0.7])
    await button('Save…').click()
    await named('Logged')
    await samples.getByRole('checkbox', { name: 'A', exact: true }).check()
    await loaded()
    await change('Logged', 'Adjust the gate')
    await says('%')
    assert.match(questions.at(-1), /different shape in B.*only in A/)
    assert.ok(!await samples.getByRole('checkbox', { name: 'B' }).isChecked())
    await button('Cancel').click()
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).uncheck()
    await choose('Vertical axis', 'Y')

    // Colours: one series on its own, then back
    await choose('Colour by', 'CD3')
    await pane.locator('summary', { hasText: 'Appearance' }).click()
    await pane.getByLabel('Colour of A', { exact: true }).fill('#ff0000')
    await pane.locator('.legend div', { hasText: /^A$/ }).waitFor()
    await pane.getByRole('button', { name: 'Reset the colour of A' }).click()
    await pane.locator('.legend div', { hasText: /^A$/ }).waitFor({ state: 'detached' })
    await pane.getByLabel('Size of A').fill('14')
    await pane.getByLabel('Opacity of A, %').fill('80')
    for (const marker of ['Square', 'Diamond', 'Triangle', 'Cross', 'Ring']) {
      await pane.getByLabel('Marker of A').selectOption({ label: marker })
      await shot(`3-${marker}`)
    }

    // Pictures
    for (const [kind, start] of [['PNG', '89504e47'], ['JPEG', 'ffd8ff'], ['TIFF', '49492a00']]) {
      const download = page.waitForEvent('download')
      await pane.getByLabel('Save picture').selectOption(kind)
      const path = screenshots ? join(screenshots, `truth-picture.${kind.toLowerCase()}`) : join(temporary, kind)
      await (await download).saveAs(path)
      const bytes = await readFile(path)
      assert.ok(bytes.toString('hex').startsWith(start) && bytes.length > 5_000, `${kind} should be a picture`)
    }

    // Histogram and smoothed line
    await pane.getByLabel('Draw as').selectOption({ label: 'Histogram' })
    await pane.locator('.axes .name', { hasText: 'Number of cells' }).waitFor()
    await shot('4-histogram')
    await pane.getByLabel('Draw as').selectOption({ label: 'Smoothed line' })
    await choose('Vertical axis', 'Big')
    await pane.locator('.axes .name', { hasText: 'Average Big' }).waitFor()
    await shot('5-line')
    await pane.getByLabel('Draw as').selectOption({ label: 'Points' })
    await choose('Vertical axis', 'Y')
    step('drawing choices work')

    // Results that change are drawn again
    const equation = (text) => analyse('Cell types and channels', 'Make a channel from an equation', async (fields) => {
      await fields.getByLabel('Equation', { exact: true }).fill(text)
      await fields.getByLabel(/^Name/).first().fill('Made')
      const replace = fields.getByRole('checkbox', { name: /replace/i })
      if (await replace.count()) await replace.check()
    })
    await equation('[Big] * 2')
    await look('Plot 1')
    await choose('Colour by', 'Made')
    await pane.locator('.legend .bar span', { hasText: '401000' }).or(pane.locator('.legend .bar span', { hasText: '400000' })).first().waitFor()
    await equation('[Big] * 3')
    await look('Plot 1')
    await pane.locator('.legend .bar span', { hasText: /^60[01]000$/ }).first().waitFor()

    // Limits typed for a log axis on a result mean what they say
    await analyse('Plots', 'Histogram', async (fields) => {
      await fields.getByRole('combobox', { name: 'Channel', exact: true }).selectOption('CD3')
      await fields.getByRole('combobox', { name: 'Channel scale' }).selectOption('Log')
    })
    const chart = pane.locator('.figure').first()
    await chart.locator('.main-svg').first().waitFor()
    await chart.locator('summary').click()
    await chart.getByLabel('Horizontal from').fill('10')
    await chart.getByLabel('Horizontal to').fill('1000')
    await page.waitForTimeout(300)
    assert.deepEqual(await chart.locator('.chart').evaluate((c) => c.layout.xaxis.range), [1, 3])
    await look('Plot 1')

    // A plot that cannot load keeps its old names, says so, and can try again
    await page.route('**/points', (route) => route.fulfill({ status: 409, json: { detail: 'Wait for the current analysis' } }))
    await pane.getByLabel('Vertical axis').selectOption({ label: 'Big' })
    await pane.getByText('This plot has not been updated. Wait for the current analysis').waitFor()
    assert.equal(await pane.locator('.axes .name').last().textContent(), 'Y')
    await shot('6-stale')
    await page.unroute('**/points')
    await button('Try again').click()
    await loaded()
    assert.equal(await pane.locator('.axes .name').last().textContent(), 'Big')

    // A gate cannot be adjusted once its channel is gone
    await rectangle([0.2, 0.2], [0.6, 0.6])
    await button('Save…').click()
    await named('Lost')
    await page.getByRole('button', { name: 'Samples…' }).click()
    answer = ''
    await page.getByRole('button', { name: 'Big ✎' }).click()
    await page.getByRole('button', { name: 'Big ✎' }).waitFor({ state: 'detached' })
    answer = true

    // The samples table saves once, and values can be cleared
    const saved = []
    page.on('request', (r) => r.method() === 'PATCH' && saved.push(r.postDataJSON()))
    const value = page.getByLabel('Value of A')
    assert.equal(await value.inputValue(), '')
    await value.pressSequentially('12.5')
    await value.press('Enter')
    await page.waitForTimeout(300)
    await value.fill('')
    await value.press('Enter')
    await page.waitForTimeout(300)
    assert.deepEqual(saved, [{ annotation: 12.5 }, { annotation: null }])
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    const menu = await pane.getByRole('combobox', { name: 'Change Lost' }).locator('option').allInnerTexts()
    assert.ok(menu.length && !menu.includes('Adjust the gate'), `${menu}`)
    step('plots keep up with changes')

    // Spots by typing, then editing; outlines by dragging
    await pane.locator('summary', { hasText: 'Surfaces, drawings and images' }).click()
    await button('Type spots…').click()
    const positions = page.getByRole('textbox', { name: 'Positions' })
    await positions.fill('5, 5, 1\n10 oops')
    await page.getByRole('dialog').getByRole('textbox', { name: 'Name' }).fill('Vessels')
    await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
    await page.getByText('“10 oops” should be two or three numbers').waitFor()
    await positions.fill('5, 5, 1\n10\t12\t2')
    await named('Vessels')
    await button('Edit Vessels').click()
    assert.equal(await positions.inputValue(), '5, 5, 1\n10, 12, 2')
    await page.keyboard.press('Escape')
    await button('Draw outlines').click()
    await loaded()
    for (const [x, y] of [[0.3, 0.3], [0.45, 0.3], [0.4, 0.5]]) await click(x, y)
    await button('Save…').click()
    await named('Follicle')
    const recoloured = page.waitForRequest((r) => r.method() === 'PUT')
    await pane.getByLabel('Colour of Follicle').fill('#00aa00')
    assert.equal((await recoloured).postDataJSON().colour, '#00aa00')
    await button('Edit Follicle').click()
    const at = async (x, y) => {
      const b = await pane.locator('.canvas').boundingBox()
      return [b.x + x * b.width, b.y + y * b.height]
    }
    await page.waitForTimeout(500)
    await page.mouse.move(...await at(0.4, 0.5))
    await page.mouse.down()
    await page.mouse.move(...await at(0.4, 0.7), { steps: 5 })
    await page.mouse.up()
    const moved = page.waitForRequest((r) => r.method() === 'PUT')
    await button('Save…').click()
    await named('Follicle')
    const outline = (await moved).postDataJSON()
    assert.equal(outline.colour, '#00aa00')
    assert.ok(outline.parts[0][2][1] < outline.parts[0][0][1] - 5, `${outline.parts[0]}`)
    await shot('7-drawings')

    // Surfaces
    await analyse('Surfaces and random cells', 'Make a surface around cells', async (fields) => {
      const radius = fields.getByLabel(/radius/i).first()
      if (await radius.count()) await radius.fill('3')
    })
    await look('Plot 1')
    const surface = pane.getByRole('group', { name: 'Surfaces to show' })
    await surface.getByRole('checkbox').first().check()
    const patched = page.waitForRequest((r) => r.method() === 'PATCH' && r.url().includes('/surfaces/'))
    await surface.getByLabel(/^Opacity/).fill('75')
    await surface.getByLabel(/^Opacity/).press('Enter')
    assert.equal((await patched).postDataJSON().opacity, 0.75)

    // Exact angles in 3D
    await pane.getByRole('checkbox', { name: '3D' }).check()
    await pane.getByLabel('Turn in degrees').fill('90')
    await pane.getByLabel('Turn in degrees').press('Enter')
    await shot('8-3d')
    await pane.getByRole('checkbox', { name: '3D' }).uncheck()
    step('drawings and surfaces work')

    // Save, then open the same file as an addition and instead
    await folder(temporary)
    await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
    await page.getByRole('textbox', { name: 'File name' }).fill('study')
    await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    await folder(join(temporary, 'data'))
    await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
    await page.getByRole('dialog').getByRole('button', { name: /^study\.cytomap/ }).waitFor()
    await page.keyboard.press('Escape')
    const reopen = async (how) => {
      await folder(temporary)
      await page.getByRole('button', { name: 'Open…' }).click()
      await page.getByRole('button', { name: /^study\.cytomap/ }).click()
      await page.getByRole('button', { name: how }).click()
      await page.getByRole('dialog').waitFor({ state: 'detached' })
    }
    await reopen('Add to this one')
    assert.equal(await samples.getByRole('checkbox').count(), 5)
    await reopen('Open instead')
    assert.match(questions.at(-1), /unsaved changes will be lost/)
    assert.equal(await samples.getByRole('checkbox').count(), 3)
    await page.getByRole('combobox', { name: 'Cell types and channels' }).selectOption({ label: 'Make a channel from an equation' })
    assert.equal(await pane.getByRole('group', { name: 'Samples' }).getByRole('checkbox', { checked: true }).count(), 3)

    // Settings are kept, and the page finds an analysis that was running before it loaded
    await page.getByLabel('View', { exact: true }).selectOption('Dark')
    await page.getByLabel('View', { exact: true }).selectOption('Large text')
    const running = { id: 99, title: 'Slow analysis', status: 'running', fraction: 0.5, message: 'Halfway', result: null }
    await page.route('**/api/project', async (route) => {
      const response = await route.fetch()
      await route.fulfill({ response, json: { ...await response.json(), job: running } })
    })
    let stopped = 0
    await page.route('**/api/jobs/99', async (route) => {
      if (route.request().method() === 'DELETE') stopped++
      await route.fulfill({ json: running })
    })
    await page.reload()
    await page.getByRole('status').filter({ hasText: 'Halfway' }).waitFor()
    assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark')
    await shot('9-dark')
    answer = false
    await page.getByRole('button', { name: 'Close Slow analysis' }).click()
    assert.match(questions.at(-1), /still running/)
    assert.equal(stopped, 0)
    answer = true
    await look('Plot')
    await loaded()
    await shot('10-dark-plot')
    await page.getByRole('button', { name: 'Close Slow analysis' }).click()
    await page.getByRole('tab', { name: 'Slow analysis' }).waitFor({ state: 'detached' })
    assert.equal(stopped, 1)
    step('nothing is lost')
  }, { expected: /409/ })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
