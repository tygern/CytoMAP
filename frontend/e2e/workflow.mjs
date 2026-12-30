// Import, view, save and reopen: node e2e/workflow.mjs [DATA_FOLDER] [SCREENSHOT_FOLDER]
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { outlineCells, withApp } from './app.mjs'

const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))
const screenshots = process.argv[3]
const data = process.argv[2] || join(temporary, 'data')

if (!process.argv[2]) {
  const rows = (offset) => Array.from({ length: 400 }, (_, i) =>
    `${(i % 20) + offset},${Math.floor(i / 20)},${i}`).join('\n')
  for (const sample of ['A', 'B']) {
    await mkdir(join(data, sample), { recursive: true })
    await writeFile(join(data, sample, 'export_T.csv'), `Position X,Position Y,CD3\n${rows(0)}\n`)
    await writeFile(join(data, sample, 'export_B.csv'), `Position X,Position Y,CD3\n${rows(30)}\n`)
  }
}

try {
  await withApp([], async (page) => {
    const shot = (name) =>
      screenshots && page.screenshot({ path: join(screenshots, `${name}.png`) })
    const browseTo = async (folder) => {
      await page.evaluate((path) => localStorage.setItem('cytomap:last-folder', path), folder)
    }
    page.on('dialog', (dialog) => dialog.accept())
    const button = (name) => page.locator('.pane:visible').getByRole('button', { name })
    const status = page.locator('.pane:visible').getByRole('status')
    const countSamples = async () => {
      await page.getByRole('button', { name: 'Samples…' }).click()
      const count = await page.getByRole('textbox', { name: /^Name of/ }).count()
      await page.getByRole('button', { name: 'Close', exact: true }).click()
      return count
    }
    /** Open an analysis, let the test fill it in, then run it and wait for the result. */
    const analyse = async (section, title, fill = () => {}) => {
      await page.getByRole('combobox', { name: section, exact: true }).selectOption({ label: title })
      const form = page.locator('.pane:visible form.analysis')
      await fill(form)
      await form.getByRole('button', { name: 'Run' }).click()
      const pane = page.locator('.pane:visible')
      await pane.locator('.results, .running [role=alert]').waitFor({ timeout: 120_000 })
      const problem = pane.locator('[role=alert]')
      if (await problem.count()) throw new Error(`${title}: ${await problem.innerText()}`)
      return pane
    }
    /** Wait until the plot is not blank. */
    const expectPoints = async () => {
      const plot = page.locator('.pane:visible .canvas > div').first()
      for (let tries = 0; tries < 20; tries++) {
        await page.waitForTimeout(400)
        const bytes = [...await plot.screenshot()]
        const coloured = await page.evaluate(async (data) => {
          const bitmap = await createImageBitmap(new Blob([new Uint8Array(data)]))
          const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d')
          context.drawImage(bitmap, 0, 0)
          // Leave out the top, where the legend is, and the frame at the edges.
          const [w, h] = [bitmap.width - 40, Math.floor(bitmap.height * 0.6)]
          const found = context.getImageData(20, Math.floor(bitmap.height * 0.3), w, h).data
          let count = 0
          for (let i = 0; i < found.length; i += 4) {
            if (Math.max(found[i], found[i + 1], found[i + 2]) - Math.min(found[i], found[i + 1], found[i + 2]) > 60) count++
          }
          return count
        }, bytes)
        if (coloured > 50) return
      }
      throw new Error('The plot is blank')
    }
    const tickAll = (form, group) =>
      form.getByRole('group', { name: group, exact: true }).getByRole('checkbox', { name: 'All', exact: true }).check()

    // Import
    await page.getByText('Start with your data').waitFor()
    await browseTo(data)
    await page.getByRole('button', { name: 'Choose files…' }).click()
    await page.locator('.files li').first().waitFor()
    await shot('1-browse')
    await page.getByRole('button', { name: 'Import CSVs from this folder' }).click()
    const dialog = page.getByRole('dialog', { name: 'Import CSV files' })
    await dialog.waitFor()
    await shot('2-import')
    await dialog.getByRole('textbox', { name: /^Name for/ }).first().fill('Renamed type')
    const started = Date.now()
    await dialog.getByRole('button', { name: /^Import \d+ sample/ }).click()
    await dialog.waitFor({ state: 'detached', timeout: 60_000 })
    const imported = await countSamples()
    console.log(`imported ${imported} samples in ${Date.now() - started} ms`)
    assert.ok(imported >= 2)

    // View
    await page.locator('canvas').first().waitFor()
    await button(/^Renamed type/).click()
    await status.filter({ hasText: ' of ' }).waitFor()
    await page.waitForTimeout(500)
    await shot('3-cell-type')

    // Gate: draw inside the cell type and save it
    const inside = await outlineCells(page)
    assert.ok(inside > 0)
    await button('Save…').click()
    await page.getByRole('textbox', { name: 'Name', exact: true }).fill('Middle')
    await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
    await button(/^Middle/).waitFor()
    assert.match(await button(/^Middle/).innerText(), new RegExp(inside.toLocaleString()))
    await shot('4-gate')
    console.log(`gated ${inside.toLocaleString()} cells`)

    // Analyse
    await analyse('Neighbourhoods and regions', 'Make neighbourhoods', async (form) => {
      await shot('5-form')
      if (!process.argv[2]) await form.getByRole('textbox', { name: 'Radius' }).fill('3')
    })
    const regions = await analyse('Neighbourhoods and regions', 'Find regions or clusters', async (form) => {
      await tickAll(form, 'Cell types')
      await form.getByRole('combobox', { name: 'How many regions' }).selectOption('Choose myself')
      await form.getByRole('textbox', { name: 'Number of regions' }).fill('4')
      await shot('6-cluster-form')
    })
    await regions.locator('.js-plotly-plot .main-svg').first().waitFor()
    await page.waitForTimeout(800)
    await shot('7-cluster')
    await analyse('Regions', 'Region interactions', async (form) => {
      const model = form.getByRole('combobox', { name: 'Model' })
      await model.selectOption({ index: 1 })
    })
    await page.waitForTimeout(800)
    await shot('8-interactions')
    console.log('found regions and their interactions')

    // Colour the plot by region
    await page.getByRole('tab', { name: 'Plot 1' }).click()
    await page.getByRole('combobox', { name: 'Rows to plot' }).selectOption('raster')
    await page.getByLabel('Colour by').selectOption({ label: 'Regions' })
    await page.locator('.pane:visible .legend button').first().waitFor()
    await page.waitForTimeout(500)
    await shot('9-regions')
    const canvas = await page.locator('.pane:visible canvas').elementHandle()
    await page.getByRole('checkbox', { name: '3D' }).check()
    await page.waitForTimeout(800)
    await shot('10-3d')
    await page.getByRole('checkbox', { name: '3D' }).uncheck()
    assert.ok(await canvas.evaluate((c) => c.isConnected), 'changing to 3D should keep the same canvas')

    // Every plot shares one WebGL drawing, since browsers allow only a few
    await page.getByRole('button', { name: '+ New plot' }).click()
    await expectPoints()
    await page.getByRole('tab', { name: 'Plot 1' }).click()
    await expectPoints()
    const picture = page.waitForEvent('download')
    await page.locator('.pane:visible').getByLabel('Save picture').selectOption('PNG')
    await (await picture).saveAs(join(screenshots ?? temporary, 'saved-picture.png'))

    // Save
    await browseTo(temporary)
    await page.locator('.top').getByRole('button', { name: 'Save…' }).click()
    await page.getByRole('textbox', { name: 'File name' }).fill('study')
    await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    assert.equal(await page.locator('.workspace').innerText(), 'study')

    // Remove a sample, then get it back by reopening the file
    await page.getByRole('button', { name: 'Samples…' }).click()
    await shot('11-samples')
    await page.getByRole('button', { name: /^Remove .* from the workspace$/ }).first().click()
    await page.getByText('study (not saved)').waitFor()
    await page.getByRole('button', { name: 'Close', exact: true }).click()
    assert.equal(await countSamples(), imported - 1)
    await page.getByRole('button', { name: 'Open…' }).click()
    await page.getByRole('button', { name: /^study\.cytomap/ }).click()
    await page.getByRole('button', { name: 'Open instead' }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    assert.equal(await countSamples(), imported)
    await button(/^Middle/).waitFor()
    console.log('saved and reopened')
  })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
