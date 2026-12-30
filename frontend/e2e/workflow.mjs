// Import, view, save and reopen: node e2e/workflow.mjs [DATA_FOLDER] [SCREENSHOT_FOLDER]
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { outlineCells, withApp } from './app.mjs'

const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))
const screenshots = process.argv[3]
const data = process.argv[2] ?? join(temporary, 'data')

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
    const samples = page.locator('.samples li')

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
    const firstType = dialog.getByRole('textbox', { name: /^Name for/ }).first()
    await firstType.fill('Renamed type')
    const started = Date.now()
    await dialog.getByRole('button', { name: /^Import \d+ sample/ }).click()
    await dialog.waitFor({ state: 'detached', timeout: 60_000 })
    const imported = await samples.count()
    console.log(`imported ${imported} samples in ${Date.now() - started} ms`)
    assert.ok(imported >= 2)

    // View
    await page.locator('canvas').first().waitFor()
    await page.getByRole('button', { name: /^Renamed type/ }).click()
    const status = page.getByRole('status').filter({ hasText: ' of ' })
    await status.waitFor()
    await page.waitForTimeout(500)
    await shot('3-cell-type')
    assert.ok((await outlineCells(page)) > 0)

    // Save
    await browseTo(temporary)
    await page.getByRole('button', { name: 'Save…' }).click()
    await page.getByRole('textbox', { name: 'File name' }).fill('study')
    await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    assert.equal(await page.locator('.workspace').innerText(), 'study')

    // Remove a sample, then get it back by reopening the file
    await page.getByRole('button', { name: /^Remove/ }).first().click()
    await page.getByText('study (not saved)').waitFor()
    assert.equal(await samples.count(), imported - 1)
    await page.getByRole('button', { name: 'Open…' }).click()
    await page.getByRole('button', { name: /^study\.cytomap/ }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    assert.equal(await samples.count(), imported)
    await page.getByRole('button', { name: /^Renamed type/ }).waitFor()
    console.log('saved and reopened')
  })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
