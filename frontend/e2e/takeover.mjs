// Check that only the newest window can use the workspace: node e2e/takeover.mjs
import assert from 'node:assert/strict'
import { withApp } from './app.mjs'

// Enough cells for an analysis to go on while pages load.
await withApp(['--demo', process.env.CYTOMAP_SLOW ? '25000' : '8000'], async (first, url) => {
  const cover = (page) => page.getByRole('dialog', { name: 'CytoMAP is open in another window' })
  const loaded = (page) => page.locator('.pane:visible .plot[data-ready]').waitFor()
  const samples = (page) => page.getByRole('dialog', { name: 'Samples and contents' })
  /** Come back to a window. A browser without a screen does not always say so by itself. */
  const comeBack = async (page) => {
    await page.bringToFront()
    await page.evaluate(() => { window.dispatchEvent(new Event('focus')) })
  }
  /** The address that the small window opens too. */
  const another = async () => {
    const page = await first.context().newPage()
    page.setDefaultTimeout(8_000)
    page.on('dialog', (d) => d.accept())
    await page.goto(url)
    return page
  }
  const name = async (page) => (await page.evaluate(async () => (await fetch('/api/project')).json())).samples[0].name
  const changed = []
  first.on('response', (r) => r.request().method() === 'PATCH' && changed.push([r.request().postDataJSON().name, r.status()]))
  first.on('dialog', (d) => d.accept())

  await loaded(first)
  await first.reload()
  await loaded(first)
  await comeBack(first)
  assert.equal(await cover(first).count(), 0)
  console.log('loading a page again is not another window')

  // Typed, but not saved
  await first.getByRole('button', { name: 'Samples…' }).click()
  const before = await name(first)
  const box = samples(first).getByLabel(`Name of ${before}`)
  await box.fill('Typed')
  const second = await another()
  await loaded(second)
  await comeBack(first)
  await cover(first).waitFor()
  assert.equal(await box.inputValue(), 'Typed')
  // The cover stays, and nothing under it can be reached
  for (let i = 0; i < 3; i++) await first.keyboard.press('Escape')
  await cover(first).waitFor()
  await assert.rejects(first.getByRole('button', { name: 'Open…' }).click({ timeout: 500 }))
  assert.equal(await name(second), before)
  await second.getByRole('button', { name: 'Samples…' }).click()
  await samples(second).getByLabel(`Name of ${before}`).fill('Second')
  await samples(second).getByLabel(`Name of ${before}`).press('Enter')
  await samples(second).getByLabel('Name of Second').waitFor()
  assert.equal(await cover(second).count(), 0)
  console.log('another window takes over')

  // Taking it back shows how things are now, and covers the other, which finds out as soon as it asks for something
  await cover(first).getByRole('button', { name: 'Use it here' }).click()
  await loaded(first)
  assert.equal(await cover(first).count(), 0)
  await samples(second).getByLabel('Name of Second').fill('Refused')
  await samples(second).getByLabel('Name of Second').press('Enter')
  await cover(second).waitFor()
  assert.equal(await name(second), 'Second')
  await first.getByRole('button', { name: 'Samples…' }).click()
  await samples(first).getByLabel('Name of Second').fill('First')
  await first.keyboard.press('Escape')
  await samples(first).waitFor({ state: 'detached' })
  assert.equal(await name(first), 'First')
  // Leaving the box to cover it tried to save it, which was refused.
  assert.deepEqual(changed, [['Typed', 423], ['First', 200]])
  await second.close()
  console.log('the first window can take it back')

  // An analysis goes on while windows change, and its result appears in the newest
  const title = 'Dimensionality reduction'
  const start = async (page, name) => {
    await page.getByRole('combobox', { name: 'Advanced', exact: true }).selectOption({ label: title })
    const form = page.locator('form.analysis:visible')
    await form.getByRole('group', { name: 'Channels' }).getByRole('checkbox', { name: 'All', exact: true }).check()
    await form.getByLabel('Method').selectOption('t-SNE')
    await form.getByRole('textbox', { name: 'Name for the new channels' }).fill(name)
    await form.getByRole('button', { name: 'Run', exact: true }).click()
    await page.locator('.running:visible').waitFor()
  }
  const job = async (page) => (await page.evaluate(async () => (await fetch('/api/project')).json())).job
  await start(first, 'One')
  await first.reload()
  const tab = (page) => page.getByRole('tab', { name: title })
  await tab(first).waitFor()
  assert.ok(await job(first), 'it should still be running')
  const third = await another()
  await tab(third).waitFor()
  await cover(first).waitFor()
  await third.locator('.results:visible').waitFor({ timeout: 60_000 })
  assert.equal(await first.locator('.results').count(), 0)
  // This one ends after the window that started it was covered, and before that is used again
  await third.bringToFront()
  await start(third, 'Two')
  await cover(first).getByRole('button', { name: 'Use it here' }).click()
  await cover(third).waitFor()
  for (let i = 0; await job(third); i++) { assert.ok(i < 600, 'it should finish'); await third.waitForTimeout(100) }
  await third.bringToFront()
  await cover(third).getByRole('button', { name: 'Use it here' }).click()
  await loaded(third)
  assert.ok((await third.getByLabel('Colour by').locator('option').allInnerTexts()).some((o) => o.startsWith('Two')))
  await comeBack(first)
  await cover(first).waitFor()
  console.log('analyses go on whichever window is in use')
}, { expected: /423/ })
