// Run every analysis from its form: node e2e/analyses.mjs [WORKSPACE] [SCREENSHOT_FOLDER]
// Uses made-up tissue, unless given a workspace with at least two samples with cell types and channels.
import assert from 'node:assert/strict'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { withApp } from './app.mjs'
import { importTissue, makeTissue } from './tissue.mjs'

const [workspace, screenshots] = process.argv.slice(2)
const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))
// These need others to have run first, or change the samples that later ones use.
const FIRST = [
  'Make neighbourhoods', 'Find regions or clusters', 'Name, colour and combine regions',
  'Make a surface around cells', 'Make surfaces around regions',
]
// Adding cells clears the neighbourhoods and their regions.
const LAST = ['Add random cells', 'Merge samples', 'Make a sample from some cell types', 'Delete cells without a cell type']
// These need a file, so the backend tests cover them.
const SKIP = ['Add a cell type from a CSV file']
const TYPED = {
  Equation: '[CD3] + 1', 'Number of regions': '4', Values: '0 to 10', Name: 'Made', 'Name for the new channel': 'New', Radius: '50',
}
const place = (title) => (FIRST.includes(title) ? FIRST.indexOf(title) : 10 + LAST.indexOf(title))

try {
  await withApp(workspace ? [workspace] : [], async (page) => {
    page.on('dialog', (dialog) => dialog.accept())
    if (!workspace) {
      await makeTissue(join(temporary, 'data'))
      await importTissue(page, join(temporary, 'data'))
    }
    await page.evaluate((path) => localStorage.setItem('cytomap:last-folder', path), temporary)
    const menus = page.locator('.menus select')
    await menus.first().waitFor()
    const all = await menus.evaluateAll((found) => found.flatMap((menu) =>
      [...menu.options].slice(1).map((o) => ({ section: menu.ariaLabel, title: o.text }))))
    const failures = []
    for (const { section, title } of all.toSorted((a, b) => place(a.title) - place(b.title))) {
      if (SKIP.includes(title)) continue
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      const pane = page.locator('.pane:visible')
      const form = pane.locator('form.analysis')
      for (const group of await form.getByRole('group').all()) {
        const label = await group.getAttribute('aria-label')
        // A few rows are enough, and keep this quick.
        const boxes = group.getByRole('checkbox', { name: /^(?!All$)/ })
        const wanted = label === 'Samples' ? 0 : Math.min(2, await boxes.count())
        for (let i = 0; i < wanted; i++) await boxes.nth(i).check()
      }
      for (const menu of await form.getByRole('combobox').all()) {
        const [value, first] = await menu.evaluate((m) => [m.value, m.options[0].text])
        if (value === '' && first === 'Choose…') await menu.selectOption({ index: 1 })
      }
      for (const box of await form.getByRole('textbox').all()) {
        const label = (await box.getAttribute('aria-label')).replace(/ \d+$/, '')
        if (label in TYPED && !(await box.inputValue())) await box.fill(TYPED[label])
      }
      if (title === 'Find regions or clusters') {
        await form.getByRole('combobox', { name: 'How many regions' }).selectOption('Choose myself')
      }
      if (title === 'Rotate or move positions') await form.getByRole('textbox', { name: 'Turn anticlockwise by' }).fill('90')
      if (await form.getByRole('button', { name: 'Choose…' }).count()) {
        await form.getByRole('button', { name: 'Choose…' }).click()
        await page.getByRole('button', { name: 'Use this folder' }).click()
      }
      // Different axes need different channels.
      const vertical = form.getByRole('combobox', { name: 'Vertical axis' })
      if (await vertical.count()) await vertical.selectOption({ label: 'Y' })
      const started = Date.now()
      await form.getByRole('button', { name: 'Run' }).click()
      await pane.locator('.results, .running [role=alert], form [role=alert]').waitFor({ timeout: 120_000 })
      const alert = pane.locator('[role=alert]')
      const problem = (await alert.count()) ? await alert.innerText() : ''
      const charts = await pane.locator('.figure').count()
      if (charts) await pane.locator('.js-plotly-plot .main-svg').first().waitFor()
      console.log(`${problem ? '✗' : '✓'} ${title}: ${problem || `${charts} charts, ${Date.now() - started} ms`}`)
      if (problem) failures.push(title)
      if (screenshots) await page.screenshot({ path: join(screenshots, `${title.replaceAll(/\W+/g, '-')}.png`) })
      await page.locator('.tab.active').getByRole('button', { name: /^Close/ }).click()
    }
    assert.deepEqual(failures, [])
  })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
