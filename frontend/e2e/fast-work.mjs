// Check that quick work in one window ends as it was meant to, though answers are late and analyses finish before anybody
// has seen what they changed: node e2e/fast-work.mjs
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { countAlong, makeScales, plainAxis } from '../src/plotMath.ts'
import { withApp } from './app.mjs'

// Bars hold the same values as those of NumPy, even when a value is on the edge of one.
{
  const cases = []
  for (const log of [false, true]) for (const [low, high] of [[0, 55], [0, 100], [0, 1], [0.1, 0.7], [-3, 4], [1, 1000], [0.001, 7], [1e5, 1e5 + 700]]) {
    if (log && low <= 0) continue
    for (const bars of [1, 3, 10, 55, 60, 100, 195, 200]) {
      // Values on every edge, just beside it, and in between.
      const values = Float32Array.from({ length: 4 * bars + 1 }, (_, i) => low + ((high - low) * i) / (4 * bars))
      values.set([low, high])
      const settings = { ...plainAxis, log, low, high }
      const [scale] = makeScales([{ columns: [values], settings }], false, [1])
      const counts = [...countAlong(scale, values, bars)]
      assert.deepEqual([...countAlong({ ...scale, settings: { ...settings, reverse: true } }, values, bars)], counts.toReversed())
      cases.push({ at: [...values].map((v) => (log ? Math.log10(v) : v)), low: scale.low, high: scale.high, bars, counts })
    }
  }
  const [whole] = makeScales([{ columns: [Float32Array.of(0, 100)], settings: plainAxis }], false, [1])
  assert.equal(countAlong(whole, Float32Array.of(0, 29, 58, 100), 100)[29], 1)
  const compare = `
import json, sys
import numpy as np
for c in json.load(sys.stdin):
    counts, _ = np.histogram(np.array(c["at"], np.float32), c["bars"], (c["low"], c["high"]))
    assert counts.tolist() == c["counts"], (c["low"], c["high"], c["bars"])
`
  const backend = fileURLToPath(new URL('../../backend', import.meta.url))
  execFileSync('uv', ['run', '--project', backend, 'python', '-c', compare], { input: JSON.stringify(cases), stdio: ['pipe', 'inherit', 'inherit'] })
}

const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))
const write = async (sample, type, header, rows) => {
  await mkdir(join(temporary, 'data', sample), { recursive: true })
  await writeFile(join(temporary, 'data', sample, `${sample}_${type}.csv`), `${header}\n${rows.join('\n')}\n`)
}
for (const sample of ['A', 'B']) {
  const rows = Array.from({ length: 64 }, (_, i) => `${i % 8},${Math.floor(i / 8)},${i}`)
  await write(sample, 'All', 'X,Y,M', rows)
  await write(sample, 'Low', 'X,Y,M', rows.slice(0, 24))
}
// Two cells in one place, so joining the files is a guess, which gives a note.
await write('B', 'Other', 'X,Y,CD8', ['0,0,1', '0,0,2'])

try {
  await withApp([], async (page) => {
    const questions = []
    /** What to say to questions. Text is typed in. */
    let answer = true
    page.on('dialog', async (d) => {
      if (d.type() === 'beforeunload') return d.accept()
      questions.push(d.message())
      return answer === false ? d.dismiss() : d.accept(answer === true ? undefined : answer)
    })
    const pane = page.locator('.pane:visible')
    const dialog = page.getByRole('dialog')
    const button = (name) => pane.getByRole('button', { name, exact: true })
    const loaded = () => pane.locator('.plot[data-ready]').waitFor()
    /** Do something that this page does not hear of, like an analysis that has only just finished. */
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
    /** Keep back the first answer to a request, though the server has dealt with it. Returns what was sent. */
    const hold = async (url) => {
      const bodies = []
      let release
      const held = new Promise((resolve) => { release = resolve })
      let [answered, first] = [null, true]
      const waiting = new Promise((resolve) => { answered = resolve })
      await page.route(url, async (route) => {
        if (route.request().method() === 'GET') return route.continue()
        bodies.push(route.request().postDataJSON())
        if (!first) return route.continue()
        first = false
        const response = await route.fetch()
        answered()
        await held
        return route.fulfill({ response })
      })
      return { bodies, waiting, release, done: () => page.unroute(url) }
    }
    /** Keep back news that analyses have finished. */
    const hush = async () => {
      let quiet = true
      const url = '**/api/jobs/*'
      await page.route(url, async (route) => {
        const response = await route.fetch()
        const job = await response.json()
        await route.fulfill({ response, json: quiet ? { ...job, status: 'running', result: null } : job })
      })
      return async () => { quiet = false; await page.unrouteAll({ behavior: 'wait' }) }
    }
    const idle = () => until('it finishes', async () => (await project()).job === null)
    const until = async (what, check) => {
      for (let i = 0; !await check(); i++) { assert.ok(i < 100, what); await page.waitForTimeout(50) }
    }
    const form = async (section, title) => {
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      return pane.locator('form.analysis')
    }
    const samplesOf = (fields) => (name) => fields.getByRole('group', { name: 'Samples' }).getByRole('checkbox', { name, exact: true })
    const csv = async () => {
      const download = page.waitForEvent('download')
      await pane.getByLabel('Save as CSV').selectOption('plotted')
      return (await readFile(await (await download).path(), 'utf8')).trim().split('\n').map((line) => line.split(','))
    }
    const table = page.getByRole('button', { name: 'Samples…' })
    const closed = () => dialog.waitFor({ state: 'detached' })
    const unit = (name) => dialog.getByLabel(`Micrometres in one unit of ${name}`)
    const step = (text) => console.log(text)

    await page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), join(temporary, 'data'))
    await page.getByRole('button', { name: 'Choose files…' }).click()
    await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
    await dialog.getByRole('button', { name: /^Import \d/ }).click()
    await closed()
    await loaded()

    // Notes about files stay until somebody dismisses them, and notes about a change are only shown once
    const about = page.locator('.warnings', { hasText: 'about your data' })
    await about.waitFor()
    await page.reload()
    await about.getByText('in the same place').waitFor({ state: 'attached' })
    assert.equal(await page.locator('.warnings').count(), 1)
    await page.getByRole('button', { name: 'Dismiss notes about your data' }).click()
    await about.waitFor({ state: 'detached' })
    await page.reload()
    await loaded()
    assert.equal(await about.count(), 0)
    step('notes last until they are dismissed')

    // A correction made before the answer arrives is sent after it
    await table.click()
    let sent = await hold('**/api/samples/0')
    await unit('A').fill('0.5')
    await unit('A').press('Enter')
    await sent.waiting
    await unit('A').fill('1')
    await unit('A').press('Enter')
    await dialog.getByLabel('Name of A').fill('Control')
    sent.release()
    await dialog.getByLabel('Name of A').press('Enter')
    await dialog.getByLabel('Name of Control').waitFor()
    assert.deepEqual(sent.bodies.flatMap(({ microns }) => microns ?? []), [0.5, 1])
    await until('it is saved', async () => (await project()).samples[0].microns === 1)
    assert.equal(await unit('Control').inputValue(), '1')
    await sent.done()

    // An analysis that has just finished does not get in the way of a typed box
    await behind('PATCH', '/api/samples/0', { annotation: 5 })
    await unit('Control').fill('0.25')
    await unit('Control').press('Enter')
    await until('it is saved', async () => (await project()).samples[0].microns === 0.25)
    await until('the new value is shown', async () => await dialog.getByLabel('Value of Control').inputValue() === '5')
    assert.equal(await dialog.getByRole('alert').count(), 0)
    // After a refusal the text stays with the saved value beside it, until people decide
    await page.route('**/api/samples/0', (route) => route.fulfill({ status: 409, json: { detail: 'Wait for the current analysis' } }))
    await unit('Control').fill('0.75')
    await unit('Control').blur()
    await dialog.getByText('Saved: 0.25').waitFor()
    await page.unroute('**/api/samples/0')
    assert.equal(await unit('Control').inputValue(), '0.75')
    await unit('Control').focus()
    await unit('Control').blur()
    await page.waitForTimeout(200)
    assert.equal((await project()).samples[0].microns, 0.25)
    // Correcting it leaves nothing to ask about, even once the sample has another name
    await dialog.getByLabel('Name of Control').fill('A')
    await dialog.getByLabel('Name of Control').press('Enter')
    await unit('A').fill('1')
    await unit('A').press('Enter')
    await until('it is saved', async () => (await project()).samples[0].microns === 1)
    // Nothing typed is not the same as zero
    const value = dialog.getByLabel('Value of A')
    for (const [typed, saved] of [['0', 0], ['', null], ['0', 0]]) {
      await value.fill(typed)
      await value.press('Enter')
      await until(`${typed} is saved`, async () => (await project()).samples[0].annotation === saved)
      assert.equal(await value.inputValue(), typed)
    }
    await page.keyboard.press('Escape')
    await closed()
    assert.deepEqual(questions, [])
    step('boxes show what is saved')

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
    held.release()
    const saved = async () => (await project()).drawings.Spot?.parts[0]
    const read = [[1.5, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    await until('it is saved', saved)
    assert.deepEqual(await saved(), read)
    await page.waitForTimeout(200)
    assert.equal(await positions.inputValue(), `${good}\n11, 12`)
    await held.done()
    await keep.click()
    await closed()
    assert.deepEqual(await saved(), [...read, [11, 12]])
    step('typed spots are read one way, and none are lost')

    // Sorting waits for a group that is still being saved
    await table.click()
    const grouping = await hold('**/api/samples/0')
    await dialog.getByLabel('Group of A').fill('3')
    await dialog.getByRole('button', { name: 'Sort by group' }).click()
    await grouping.waiting
    await page.waitForTimeout(100)
    grouping.release()
    await until('they are sorted', async () => (await project()).samples.map((s) => s.name).join('') === 'BA')
    await grouping.done()
    await dialog.getByRole('button', { name: 'Move A up' }).click()
    await until('they are back', async () => (await project()).samples[0].name === 'A')
    await page.keyboard.press('Escape')
    await closed()
    step('sorting waits for what was typed')

    // Nothing runs on samples that have changed since they were shown, and the settings stay for another try
    const scan = await form('Neighbourhoods and regions', 'Make neighbourhoods')
    await samplesOf(scan)('B').uncheck()
    await scan.getByLabel('Radius').fill('2')
    await analyse('manage.move', { samples: [1], x: 1 })
    await button('Run').click()
    await scan.getByText('Nothing was run, because the samples have changed since this was shown').waitFor()
    assert.equal((await project()).samples[0].raster, null)
    // Edits made while it starts are not lost, and are not part of the result
    sent = await hold('**/neighbourhoods.neighbourhoods/run')
    await button('Run').click()
    await sent.waiting
    await scan.getByLabel('Radius').fill('3')
    sent.release()
    await pane.locator('.results').waitFor({ timeout: 60_000 })
    await sent.done()
    await page.getByRole('tab', { name: 'Make neighbourhoods' }).first().click()
    assert.equal(await scan.getByLabel('Radius').inputValue(), '3')
    assert.equal((await project()).samples[0].raster.radius, 2)
    step('analyses use what was chosen')

    // Limits on regions are numbers, so they are checked when the regions change
    await analyse('neighbourhoods.cluster', {
      samples: [0, 1], data: 'cells', channels: [{ name: 'M' }], number: 'Choose myself', n_clusters: 2, name: 'Halves', algorithm: 'k-means',
    })
    const classes = (names, numbers) => analyse('neighbourhoods.annotate', {
      model: 'Halves', name: 'Classes', replace: true, groups: names.map((name, i) => ({ name, regions: numbers[i], colour: '#aa0000' })),
    })
    await classes(['Low', 'High'], ['1', '2'])
    await page.reload()
    await loaded()
    await pane.getByLabel('Horizontal axis').selectOption({ label: 'Classes' })
    await pane.getByLabel('Vertical axis').selectOption({ label: 'M' })
    await pane.getByLabel('Draw as').selectOption('histogram')
    await pane.locator('summary', { hasText: 'Scales' }).click()
    await pane.getByLabel('Horizontal from').fill('0.5')
    await pane.getByLabel('Horizontal to').fill('1.5')
    await loaded()
    const before = (await csv()).map((l) => l[1])
    await classes(['High', 'Low'], ['2', '1'])
    await pane.getByLabel('Show a slice of').selectOption({ label: 'X' })
    await pane.getByText('The regions of Classes have changed since you chose the horizontal limits').waitFor()
    await pane.getByText('Now: 1 High, 2 Low').waitFor()
    for (const name of ['Save as CSV', 'Save picture']) await until(name, () => pane.getByLabel(name).isDisabled())
    // Changing one of them does not settle the other
    await pane.getByLabel('Horizontal to').fill('2.5')
    assert.ok(await pane.getByLabel('Save as CSV').isDisabled())
    await pane.getByLabel('Horizontal from').fill('1.5')
    await button('I have checked the numbers').click()
    await loaded()
    assert.deepEqual((await csv()).map((l) => l[1]), before)
    step('limits on regions are checked')

    // An analysis does not rely on what another from this window has just changed, before anybody has seen it
    const cluster = async () => {
      const fields = await form('Neighbourhoods and regions', 'Find regions or clusters')
      await samplesOf(fields)('B').uncheck()
      await fields.getByRole('group', { name: 'Channels' }).getByRole('checkbox', { name: 'M', exact: true }).check()
      await fields.getByLabel('Method').selectOption('k-means')
      await fields.getByLabel('How many regions').selectOption('Choose myself')
      await fields.getByLabel('Number of regions').fill('2')
      await fields.getByRole('textbox', { name: 'Name for the result' }).fill('Subset')
      return fields
    }
    await cluster()
    await button('Run').click()
    await pane.locator('.results').waitFor()
    await button('Change settings').click()
    await pane.getByRole('checkbox', { name: /^Replace/ }).check()
    const share = await form('Statistics', 'Region prevalence against sample values')
    await share.getByLabel('Model', { exact: true }).selectOption('Classes')
    await share.getByLabel('Divide by these regions').fill('1')
    const reuse = await form('Neighbourhoods and regions', 'Use earlier regions on other samples')
    await reuse.getByLabel('Model', { exact: true }).selectOption('Subset')
    await samplesOf(reuse)('A').uncheck()
    let tell = await hush()
    await button('Run').click()
    await pane.locator('.running').waitFor()
    await idle()
    answer = false
    await page.getByRole('tab', { name: 'Find regions or clusters' }).click()
    await button('Run').click()
    await pane.getByText('Nothing was run').waitFor()
    assert.deepEqual(questions, [])
    await button('Run').click()
    await until('it asks', () => questions.length)
    answer = true
    assert.match(questions.pop(), /^Replace Subset\? It will also be removed from B/)
    assert.ok((await project()).samples[1].labels.includes('Subset'))
    const naming = await form('Neighbourhoods and regions', 'Name, colour and combine regions')
    await naming.getByLabel('Model', { exact: true }).selectOption('Halves')
    await naming.getByLabel('Name 1').fill('Low')
    await naming.getByLabel('Name 2').fill('High')
    await naming.getByRole('textbox', { name: 'Name for the result' }).fill('Classes')
    await naming.getByRole('checkbox', { name: /^Replace/ }).check()
    await button('Run').click()
    await pane.locator('.running').waitFor()
    await idle()
    await page.getByRole('tab', { name: 'Region prevalence' }).click()
    await button('Run').click()
    await share.getByText('Nothing was run').waitFor()
    await share.getByText('Now: 1 Low, 2 High').waitFor()
    await button('I have checked the numbers').click()
    await tell()
    await button('Run').click()
    await pane.locator('.results').waitFor()
    step('analyses do not trust what nobody has seen')

    // Values that may be wrong say so on the plot and in what is saved from it
    await page.route('**/api/project', async (route) => {
      const response = await route.fetch()
      const now = await response.json()
      Object.assign(now.samples[0], { unchecked: ['M'], warnings: ['A: M came from an earlier version', 'A: a guess'], always: ['A: a guess'] })
      await route.fulfill({ response, json: now })
    })
    await page.reload()
    await loaded()
    assert.equal(await pane.getByText('M came from an earlier version').count(), 0)
    await pane.getByText('A: a guess').waitFor()
    await pane.getByLabel('Vertical axis').selectOption({ label: 'M' })
    await pane.getByText('A: M came from an earlier version').waitFor()
    await loaded()
    const checked = await csv()
    assert.deepEqual([checked[0].at(-1), checked[1].at(-1)], ['Check', 'A: a guess'])
    assert.match(checked[0].at(-2), /^M \(undefined values may have been counted as 0 or 1\)/)
    await page.unroute('**/api/project')

    // Saving writes what was on screen. Changes of one's own do not get in the way, even an analysis that just finished
    const save = async (name) => {
      await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
      await dialog.getByRole('textbox', { name: 'File name' }).fill(name)
      await dialog.getByRole('button', { name: 'Save', exact: true }).click()
    }
    await page.evaluate((p) => localStorage.setItem('cytomap:last-folder', p), temporary)
    await page.reload()
    await loaded()
    const move = await form('Samples', 'Rotate or move positions')
    await move.getByLabel('Then add to X').fill('5')
    tell = await hush()
    await move.getByRole('button', { name: 'Run', exact: true }).click()
    await pane.locator('.running').waitFor()
    await idle()
    await save('Control')
    await closed()
    await tell()
    await pane.locator('.results').waitFor()
    // The same again after quick changes
    await table.click()
    await dialog.getByLabel('Group of A').fill('4')
    await dialog.getByLabel('Group of A').press('Enter')
    await dialog.getByRole('button', { name: 'Sort by group' }).click()
    await page.keyboard.press('Escape')
    await closed()
    await save('Control')
    await closed()
    step('saving includes what has just finished')

    // Fast work in one window, with answers that arrive late and out of order, ends as it was meant to
    let seed = 1
    const late = () => { seed = (seed * 16807) % 2147483647; return seed % 250 }
    await page.route('**/api/**', async (route) => {
      const response = await route.fetch().catch(() => null)
      await new Promise((next) => { setTimeout(next, late()) })
      await (response ? route.fulfill({ response }) : route.abort()).catch(() => {})
    })
    await page.getByRole('tab', { name: /^Plot/ }).first().click()
    const { length: asked } = questions
    let low = 'Low'
    for (const round of [1, 2, 3]) {
      // Nothing here waits for an answer, except to find what the next step needs.
      const fast = await form('Samples', 'Rotate or move positions')
      await samplesOf(fast)('A').uncheck()
      await fast.getByLabel('Then add to X').fill(String(round))
      await button('Run').click()
      await table.click()
      await dialog.getByLabel('Group of A').fill(String(10 + round))
      await dialog.getByLabel('Value of A').fill(String(round - 1))
      await unit('A').fill(String(round))
      await dialog.getByLabel('Name of B').fill(`B${round}`)
      await dialog.getByLabel('Name of B').fill('B')
      await dialog.getByLabel('Group of B').fill(String(20 + round))
      await unit('B').fill('9')
      await unit('B').press('Enter')
      await unit('B').fill(String(2 * round))
      await page.keyboard.press('Escape')
      await closed()
      await page.getByRole('tab', { name: /^Plot/ }).first().click()
      answer = `Low${round}`
      await pane.getByRole('combobox', { name: `Change ${low}` }).selectOption({ label: 'Rename…' })
      await until('it asks for a name', () => questions.length === asked + round)
      answer = true
      low = `Low${round}`
      await save('Mixed')
      await closed()
      const last = await form('Neighbourhoods and regions', 'Make neighbourhoods')
      await samplesOf(last)('A').check()
      await samplesOf(last)('B').check()
      await last.getByLabel('Radius').fill(String(round))
      await button('Run').click()
      await pane.locator('.results').waitFor()
      const now = await project()
      const [a, b] = ['A', 'B'].map((name) => now.samples.find((s) => s.name === name))
      assert.deepEqual([a.group, a.annotation, a.microns, a.name], [10 + round, round - 1, round, 'A'])
      assert.deepEqual([b.group, b.microns, b.name], [20 + round, 2 * round, 'B'])
      assert.deepEqual([a.raster.radius, b.raster.radius], [round, round])
      assert.ok(a.gates.some((g) => g.path[0] === low) && !a.gates.some((g) => g.path[0] === 'Low'))
      await table.click()
      assert.deepEqual(
        [await dialog.getByLabel('Group of A').inputValue(), await dialog.getByLabel('Value of A').inputValue(), await unit('B').inputValue()],
        [a.group, a.annotation, b.microns].map(String),
      )
      await page.keyboard.press('Escape')
      await closed()
      assert.deepEqual(await page.getByRole('alert').allInnerTexts(), [])
      await page.getByRole('tab', { name: /^Plot/ }).first().click()
    }
    assert.equal(questions.length, asked + 3)
    // Regions of the same names are replaced again and again, and their numbers are never used without a look
    await classes(['Region 1', 'Region 2'], ['1', '2'])
    await pane.getByLabel('Vertical axis').selectOption({ label: 'M' })
    await loaded()
    const prevalence = await form('Statistics', 'Region prevalence against sample values')
    await prevalence.getByLabel('Model', { exact: true }).selectOption('Classes')
    await prevalence.getByLabel('Divide by these regions').fill('1')
    const swap = await form('Neighbourhoods and regions', 'Name, colour and combine regions')
    await swap.getByLabel('Model', { exact: true }).selectOption('Classes')
    await swap.getByLabel('Made from 1').fill('2')
    await swap.getByLabel('Made from 2').fill('1')
    await swap.getByRole('textbox', { name: 'Name for the result' }).fill('Classes')
    await swap.getByRole('checkbox', { name: /^Replace/ }).check()
    const [renaming, counting] = ['Name, colour and combine regions', 'Region prevalence against sample values'].map((name) => page.getByRole('tab', { name }).last())
    const accepted = []
    page.on('response', (r) => r.url().endsWith('/statistics.prevalence/run') && r.ok() && accepted.push(r))
    for (const round of [1, 2]) {
      await renaming.click()
      if (round > 1) {
        await button('Change settings').click()
        await button('I have checked the numbers').click()
      }
      await button('Run').click()
      await until('it starts', async () => await pane.locator('.running, .results').count() > 0)
      await counting.click()
      // The news may come first, or while clicking.
      await button('Run').click({ timeout: 500 }).catch(() => {})
      await prevalence.getByText('The regions of Classes have changed since you wrote these settings').waitFor()
      assert.equal(accepted.length, round - 1)
      await until('it is not running', () => prevalence.getByRole('button', { name: 'Run', exact: true }).count())
      await idle()
      await button('I have checked the numbers').click()
      await button('Run').click()
      await until('it is accepted', () => accepted.length === round)
      await pane.locator('.results').waitFor()
      await button('Change settings').click()
    }
    assert.equal(questions.length, asked + 3)
    await page.unrouteAll({ behavior: 'wait' })
    step('fast work ends as it was meant to')
    await save('Fresh')
    await closed()

    // Another workspace starts with nothing chosen, and nobody has agreed to replace anything there
    const equation = await form('Cell types and channels', 'Make a channel from an equation')
    await equation.getByLabel('Name for the new channel').fill('Q')
    await equation.getByLabel('Equation', { exact: true }).fill('[M] > 5')
    await equation.getByRole('checkbox', { name: /^Replace/ }).check()
    await samplesOf(equation)('B').uncheck()
    await button('Run').click()
    await pane.locator('.results').waitFor()
    await page.locator('.top').getByRole('button', { name: 'Open…' }).click()
    await dialog.getByRole('button', { name: /^Control/ }).click()
    await dialog.getByRole('button', { name: 'Open instead' }).click()
    await closed()
    await loaded()
    assert.match(questions.at(-1), /unsaved changes will be lost/)
    assert.deepEqual(await page.getByRole('tab').allInnerTexts().then((names) => names.length), 1)
    const another = await form('Cell types and channels', 'Make a channel from an equation')
    assert.equal(await another.getByLabel('Equation', { exact: true }).inputValue(), '[M] > 5')
    assert.ok(!await another.getByRole('checkbox', { name: /^Replace/ }).isChecked())
    assert.ok(await samplesOf(another)('B').isChecked())
    step('another workspace starts with nothing agreed')
  }, { expected: /409/ })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
