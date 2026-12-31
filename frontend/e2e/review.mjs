// Check that numbers of regions are looked at again once they mean other cells, that results say which file they are from,
// and that nothing typed is misread or lost: node e2e/review.mjs
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { withApp } from './app.mjs'

/** Make a saved workspace look as if an earlier version made it. */
const age = (path) => execFileSync('uv', ['run', '--project', fileURLToPath(new URL('../../backend', import.meta.url)), 'python', '-c', `
import json, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as old:
    held = {name: old.read(name) for name in old.namelist()}
held["manifest.json"] = json.dumps(json.loads(held["manifest.json"]) | {"rules": 5}).encode()
with zipfile.ZipFile(sys.argv[1], "w") as new:
    for name, data in held.items():
        new.writestr(name, data)
`, path], { stdio: ['pipe', 'inherit', 'inherit'] })

const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))
for (const sample of ['A', 'B', 'C']) {
  await mkdir(join(temporary, 'data', sample), { recursive: true })
  const wide = { A: 2, B: 3, C: 4 }[sample]
  const rows = Array.from({ length: 64 }, (_, i) => [i % 8, Math.floor(i / 8), i % 8 < wide ? 1 : 9, i % 8 < wide ? 9 : 1].join())
  for (const [type, some] of [['All', rows], ['Low', rows.filter((_, i) => i % 8 < wide)]])
    await writeFile(join(temporary, 'data', sample, `${sample}_${type}.csv`), `X,Y,M,N\n${some.join('\n')}\n`)
}

try {
  await withApp([], async (page) => {
    const questions = []
    let agree = true
    page.on('dialog', (d) => {
      if (d.type() !== 'beforeunload') questions.push(d.message())
      return agree ? d.accept() : d.dismiss()
    })
    const pane = page.locator('.pane:visible')
    const dialog = page.getByRole('dialog')
    const button = (name) => pane.getByRole('button', { name, exact: true })
    const loaded = () => pane.locator('.plot[data-ready]').waitFor()
    const closed = () => dialog.waitFor({ state: 'detached' })
    const tab = (name) => page.getByRole('tab', { name, exact: true })
    /** Do something from another window. */
    const behind = (method, url, body) => page.evaluate(async ([m, u, b]) => {
      const response = await fetch(u, { method: m, headers: { 'Content-Type': 'application/json' }, body: b && JSON.stringify(b) })
      if (!response.ok) throw new Error(await response.text())
      return response.json()
    }, [method, url, body])
    const project = () => behind('GET', '/api/project')
    const analyse = async (id, options) => {
      let job = await behind('POST', `/api/analyses/${id}/run`, { options })
      while (job.status === 'running') job = await behind('GET', `/api/jobs/${job.id}`)
      assert.equal(job.status, 'done', job.message)
    }
    const until = async (what, check) => {
      for (let i = 0; !await check(); i++) { assert.ok(i < 100, what); await page.waitForTimeout(50) }
    }
    const form = async (section, title) => {
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      return pane.locator('form.analysis')
    }
    /** Let the server answer a request, but keep its answer back until told. */
    const hold = async (url) => {
      let release
      const held = new Promise((resolve) => { release = resolve })
      let answered
      const waiting = new Promise((resolve) => { answered = resolve })
      await page.route(url, async (route) => {
        const response = await route.fetch()
        answered()
        await held
        await route.fulfill({ response })
      })
      return { waiting, release: async () => { release(); await page.unrouteAll({ behavior: 'wait' }) } }
    }
    const csv = async () => {
      const download = page.waitForEvent('download')
      await pane.getByLabel('Save as CSV').selectOption('plotted')
      return (await readFile(await (await download).path(), 'utf8')).trim().split('\n').slice(1).map((line) => line.split(','))
    }
    const save = async (name) => {
      await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
      await dialog.getByRole('textbox', { name: 'File name' }).fill(name)
      await dialog.getByRole('button', { name: 'Save', exact: true }).click()
      await closed()
    }
    const step = (text) => console.log(text)

    await page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), join(temporary, 'data'))
    await page.getByRole('button', { name: 'Choose files…' }).click()
    await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
    await dialog.getByRole('button', { name: /^Import \d/ }).click()
    await closed()
    await loaded()

    // Region 1 becomes other cells, though it is still called that. The plot refreshes before anybody looks at the form
    const samples = [0, 1, 2]
    const numberBy = (order_name, name = 'Phenotypes') => analyse('neighbourhoods.cluster', {
      samples, data: 'cells', channels: [{ name: 'M' }, { name: 'N' }], algorithm: 'k-means', number: 'Choose myself', n_clusters: 2,
      name, order_by: 'One cell type or channel', order_name, replace: true,
    })
    await numberBy('M')
    await page.reload()
    await loaded()
    const regions = pane.getByRole('group', { name: 'Regions to plot' })
    const refresh = async (axis) => { await pane.getByLabel('Vertical axis').selectOption({ label: axis }) }
    await pane.getByLabel('Horizontal axis').selectOption({ label: 'M' })
    await pane.getByLabel('Only regions from').selectOption('Phenotypes')
    await regions.getByRole('checkbox', { name: 'Region 1' }).check()
    await loaded()
    assert.deepEqual(new Set((await csv()).map((l) => l[2])), new Set(['1']))
    const share = await form('Statistics', 'Region prevalence against sample values')
    await share.getByLabel('Model', { exact: true }).selectOption('Phenotypes')
    await share.getByLabel('Divide by these regions').fill('1')
    await tab('Plot 1').click()
    await numberBy('N')
    await refresh('X')
    await pane.getByText('The regions of Phenotypes have changed since you chose the regions to plot').waitFor()
    await pane.getByText('Now: 1 Region 1, 2 Region 2. Numbered by N').waitFor()
    for (const name of ['Save as CSV', 'Save picture']) await until(name, () => pane.getByLabel(name).isDisabled())
    await tab('Region prevalence against sample values').click()
    await share.getByText('Before: 1 Region 1, 2 Region 2. Numbered by M').waitFor()
    assert.ok(await button('Run').isDisabled())
    await button('I have checked the numbers').click()
    assert.ok(!await button('Run').isDisabled())
    await tab('Plot 1').click()
    await button('Clear the regions to plot').click()
    await loaded()
    await regions.getByRole('checkbox', { name: 'Region 2' }).check()
    await loaded()
    // New names for the same regions, or using them on more samples, need no review
    await analyse('neighbourhoods.annotate', {
      model: 'Phenotypes', name: 'Phenotypes', replace: true,
      groups: ['Bright', 'Dim'].map((name, i) => ({ name, regions: String(i + 1), colour: '#123456' })),
    })
    await analyse('neighbourhoods.apply_model', { model: 'Phenotypes', samples: [1] })
    await refresh('Y')
    await regions.getByRole('checkbox', { name: 'Dim' }).waitFor()
    await loaded()
    assert.ok(await regions.getByRole('checkbox', { name: 'Dim' }).isChecked())
    assert.deepEqual(new Set((await csv()).map((l) => l[2])), new Set(['1']))
    await tab('Region prevalence against sample values').click()
    assert.ok(!await button('Run').isDisabled())
    await tab('Plot 1').click()
    await button('Clear the regions to plot').waitFor({ state: 'detached' })
    await pane.getByLabel('Only regions from').selectOption({ label: 'Everything' })
    step('region numbers are looked at again once they mean other cells')

    // A decimal comma is never taken for a gap between numbers, and what is typed during a save is kept
    await pane.locator('summary', { hasText: 'Surfaces, drawings and images' }).click()
    await button('Type spots…').click()
    const positions = dialog.getByRole('textbox', { name: 'Positions' })
    const keep = dialog.getByRole('button', { name: 'Save', exact: true })
    await dialog.getByRole('textbox', { name: 'Name', exact: true }).fill('Spot')
    for (const text of ['1,5\t2', '1,5 2', '1,5, 2', '1,5;2', '1\t\t2', '\t1\t2', '5']) {
      await positions.fill(text)
      await keep.click()
      await dialog.getByText('Write decimals with a point, not a comma').waitFor()
      assert.equal(await positions.inputValue(), text)
      await positions.fill('')
      await dialog.getByRole('alert').waitFor({ state: 'detached' })
    }
    assert.deepEqual((await project()).drawings, {})
    const good = '1.5\t2\n3,4\n5, 6\n7;8\n9 10'
    await positions.fill(good)
    const held = await hold('**/api/drawings/**')
    await keep.click()
    await held.waiting
    await positions.fill(`${good}\n11, 12`)
    await held.release()
    const saved = async () => (await project()).drawings.Spot?.parts[0]
    const read = [[1.5, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    await until('it is saved', saved)
    assert.deepEqual(await saved(), read)
    await page.waitForTimeout(200)
    assert.equal(await positions.inputValue(), `${good}\n11, 12`)
    await keep.click()
    await closed()
    assert.deepEqual(await saved(), [...read, [11, 12]])
    step('typed spots are read one way, and none are lost')

    // Sorting waits for a group that is still being saved
    await page.getByRole('button', { name: 'Samples…' }).click()
    const late = await hold('**/api/samples/0')
    await dialog.getByLabel('Group of A').fill('3')
    await dialog.getByRole('button', { name: 'Sort by group' }).click()
    await late.waiting
    await page.waitForTimeout(100)
    await late.release()
    await until('they are sorted', async () => (await project()).samples.map((s) => s.name).join('') === 'BCA')

    // Many changes beside a long list of spots do not fill the memory
    const spots = Array.from({ length: 20_000 }, (_, i) => [i % 160, Math.floor(i / 160)])
    await behind('PUT', '/api/drawings/Spot', { kind: 'spots', parts: [spots], colour: '' })
    await page.keyboard.press('Escape')
    await closed()
    await refresh('X')
    await loaded()
    const cdp = await page.context().newCDPSession(page)
    const used = async () => {
      await cdp.send('HeapProfiler.collectGarbage')
      return (await cdp.send('Runtime.getHeapUsage')).usedSize / 2 ** 20
    }
    await page.getByRole('button', { name: 'Samples…' }).click()
    const edits = async (from, to) => {
      for (let i = from; i < to; i++) {
        await dialog.getByLabel('Value of B').fill(String(i))
        await dialog.getByLabel('Value of B').press('Enter')
        await until('it is saved', async () => await dialog.getByText(/^Saved:/).count() === 0)
      }
    }
    await edits(0, 5)
    const start = await used()
    await edits(5, 30)
    const grown = await used() - start
    assert.ok(grown < 10, `The page grew by ${grown.toFixed(1)} MB`)
    await page.keyboard.press('Escape')
    await closed()
    step('sorting waits, and memory is given back')

    // Neighbourhoods that are out of date say so before they are used
    const low = (values) => analyse('neighbourhoods.cell_types_from_values', { samples, channel: 'M', groups: [{ name: 'Anchor', values }], replace: true })
    await low('0 to 5')
    await analyse('neighbourhoods.neighbourhoods', { samples, method: 'Centred on cells', radius: 0.4, centres: [{ path: ['Anchor'] }] })
    await low('5 to 10')
    await refresh('Y')
    await loaded()
    const bars = await form('Plots', 'Histogram')
    assert.equal(await bars.getByText('out of date').count(), 0)
    await bars.locator('select').filter({ hasText: 'Cell centred neighbourhoods' }).selectOption({ label: 'Cell centred neighbourhoods' })
    await bars.getByText(/^A: its cell centred neighbourhoods are out of date, because .*Anchor/).waitFor()
    step('neighbourhoods that are out of date say so')

    // A result stays with the file that it was made from, even after saving as another
    const count = async () => {
      const cells = await form('Statistics', 'Cellularity')
      await cells.getByRole('checkbox', { name: 'Low', exact: true }).check()
      await button('Run').click()
      await pane.locator('.results a[href^="blob:"]').first().waitFor({ state: 'attached' })
    }
    const named = async () => {
      const download = page.waitForEvent('download')
      await pane.locator('.results a[href^="blob:"]').first().click()
      return (await download).suggestedFilename()
    }
    await count()
    await page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), temporary)
    await save('Control')
    await tab('Cellularity').waitFor()
    assert.match(await named(), /^Cellularity/)
    await save('Calibrated')
    await tab('Cellularity (earlier workspace: Control)').waitFor()
    await pane.getByText('This is from an earlier workspace, Control').waitFor()
    assert.match(await named(), /^Earlier workspace Control - Cellularity/)
    await button('Change settings').click()
    assert.ok(!await button('Run').isDisabled())
    await count()
    await tab('Cellularity').last().waitFor()
    assert.match(await named(), /^Cellularity/)
    step('results stay with the file that they were made from')
    assert.deepEqual(questions, [])

    // An older file opens as something new, which goes over the file only if people say so
    const old = join(temporary, 'Control.cytomap')
    age(old)
    const content = await readFile(old)
    await page.locator('.top').getByRole('button', { name: 'Open…' }).click()
    await dialog.getByRole('button', { name: /^Control/ }).click()
    await dialog.getByRole('button', { name: 'Open instead' }).click()
    await closed()
    await loaded()
    await page.locator('.workspace', { hasText: 'Control (not saved)' }).waitFor()
    await page.locator('.warnings summary', { hasText: 'about your data' }).click()
    await page.getByText(/These were left out.*Phenotypes/).waitFor()
    await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
    assert.equal(await dialog.getByRole('textbox', { name: 'File name' }).inputValue(), 'Control')
    agree = false
    await dialog.getByRole('button', { name: 'Save', exact: true }).click()
    await dialog.getByRole('alert').getByText('Control.cytomap already exists').waitFor()
    assert.match(questions.pop(), /already exists.*Replace it\?$/)
    assert.ok(content.equals(await readFile(old)))
    agree = true
    await dialog.getByRole('button', { name: 'Save', exact: true }).click()
    await closed()
    await page.locator('.workspace', { hasText: /^Control$/ }).waitFor()
    assert.ok(!content.equals(await readFile(old)))
    step('older files are not saved over without asking')
  }, { expected: /409/ })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
