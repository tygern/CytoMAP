// Use every part of the plot: node e2e/explore.mjs [SCREENSHOT_FOLDER]
import assert from 'node:assert/strict'
import { copyFile, mkdtemp, readFile, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { withApp } from './app.mjs'

const screenshots = process.argv[2]
const temporary = await realpath(await mkdtemp(join(tmpdir(), 'cytomap-e2e-')))
try {
  await withApp(['--demo', '20000'], async (page) => {
    const shot = async (name) => {
      await page.waitForTimeout(400)
      if (screenshots) await page.screenshot({ path: join(screenshots, `explore-${name}.png`) })
    }
    let answer
    page.on('dialog', (dialog) => dialog.accept(dialog.type() === 'prompt' ? answer : undefined))
    const pane = page.locator('.pane:visible')
    const button = (name) => pane.getByRole('button', { name, exact: true })
    const status = pane.getByRole('status')
    const canvas = pane.locator('.canvas')
    await canvas.waitFor()
    await page.waitForTimeout(500)
    const at = async (x, y) => {
      const box = await canvas.boundingBox()
      return [box.x + x * box.width, box.y + y * box.height]
    }
    const click = async (x, y) => {
      await page.mouse.click(...(await at(x, y)))
      await page.waitForTimeout(350) // deck.gl waits this long to rule out a double click.
    }
    const saveAs = async (name) => {
      await button('Save…').click()
      await page.getByRole('textbox', { name: 'Name', exact: true }).fill(name)
      await page.getByRole('dialog').getByRole('button', { name: 'Save' }).click()
      await page.getByRole('dialog').waitFor({ state: 'detached' })
    }
    const gate = (name) => pane.getByRole('list', { name: 'Cell types' }).getByRole('button', { name: new RegExp(`^${name}`) })
    const number = (text) => Number(text.match(/[\d,]+/)[0].replaceAll(',', ''))
    const openSection = (name) => pane.locator('summary', { hasText: name }).click()

    // A rectangle, then drag one corner inwards
    await button('Draw rectangle').click()
    await click(0.35, 0.3)
    await click(0.7, 0.7)
    await status.filter({ hasText: '%' }).waitFor()
    const before = number(await status.innerText())
    await page.mouse.move(...(await at(0.7, 0.7)))
    await page.mouse.down()
    await page.mouse.move(...(await at(0.6, 0.62)), { steps: 5 })
    await page.mouse.up()
    await status.filter({ hasText: '%' }).filter({ hasNotText: before.toLocaleString() }).waitFor()
    const after = number(await status.innerText())
    assert.ok(after > 0 && after < before, `${after} should be fewer than ${before}`)
    await shot('1-rectangle')
    await saveAs('Box')
    assert.equal(number((await gate('Box').innerText()).split('\n')[1]), after)

    // Adjust the saved gate, then rename it and remove it
    await pane.getByRole('combobox', { name: 'Change Box' }).selectOption('Adjust the gate')
    await pane.getByText('Drag the corners to adjust.').waitFor()
    await button('Cancel').click()
    answer = 'Square'
    await pane.getByRole('combobox', { name: 'Change Box' }).selectOption('Rename…')
    await gate('Square').click()
    await status.filter({ hasText: ' of ' }).waitFor()
    await click(0.48, 0.45)
    await shot('2-chosen')
    await gate('Square').click()

    // Colour, density, log scale, limits and slices
    const dense = page.waitForResponse((r) => r.url().endsWith('/points') && r.request().postData().includes('"density"'))
    await pane.getByLabel('Colour by').selectOption({ label: 'Point density' })
    await dense
    await pane.locator('.legend .bar span', { hasText: '100' }).waitFor()
    await shot('3-density')
    const channels = await pane.getByLabel('Vertical axis').locator('option').allInnerTexts()
    const marker = channels.find((c) => !['X', 'Y', 'Z'].includes(c))
    await pane.getByLabel('Vertical axis').selectOption({ label: marker })
    await openSection('Scales')
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).check()
    await shot('4-log')
    await pane.getByRole('checkbox', { name: 'Vertical log scale' }).uncheck()
    await pane.getByLabel('Vertical axis').selectOption({ label: 'Y' })
    await pane.getByRole('checkbox', { name: 'Same scale on each axis' }).check()
    await pane.getByLabel('Colour by').selectOption({ label: marker })
    await pane.getByLabel('Show a slice of').selectOption({ label: 'X' })
    await pane.getByRole('textbox', { name: 'Thickness of the slice' }).fill('100')
    await shot('5-slice')
    assert.ok(number(await status.innerText()) < 20_000)
    await pane.getByLabel('Show a slice of').selectOption({ label: 'Nothing' })

    // Drawings, a surface and an image
    await openSection('Surfaces, drawings and images')
    await button('Draw spots').click()
    await click(0.4, 0.4)
    await click(0.6, 0.6)
    await saveAs('Vessels')
    await button('Draw outlines').click()
    for (const [x, y] of [[0.3, 0.2], [0.4, 0.2], [0.35, 0.3]]) await click(x, y)
    await button('Add another').click()
    for (const [x, y] of [[0.6, 0.2], [0.7, 0.2], [0.65, 0.3]]) await click(x, y)
    await saveAs('Follicles')
    await page.getByRole('combobox', { name: 'Surfaces and random cells' }).selectOption({ label: 'Make a surface around cells' })
    await pane.getByRole('button', { name: 'Run' }).click()
    await pane.locator('.results').waitFor()
    await page.getByRole('tab', { name: 'Plot 1' }).click()
    await pane.getByRole('group', { name: 'Surfaces to show' }).getByRole('checkbox').first().check()
    await shot('6-surface')
    const picture = join(temporary, 'image.png')
    const drawing = await page.context().browser().newPage()
    await drawing.setViewportSize({ width: 400, height: 300 })
    await drawing.setContent('<body style="margin:0;height:100vh;background:linear-gradient(90deg,#f00,#0f0)">')
    await drawing.screenshot({ path: picture })
    await drawing.close()
    await page.evaluate((path) => localStorage.setItem('cytomap:last-folder', path), temporary)
    await button('Choose an image…').click()
    await page.getByRole('button', { name: /^image\.png/ }).click()
    await page.getByRole('dialog').waitFor({ state: 'detached' })
    const arrived = page.waitForResponse((r) => r.url().endsWith('/api/image'))
    await pane.getByRole('textbox', { name: 'Right edge of the image' }).fill('4000')
    await pane.getByRole('textbox', { name: 'Top edge of the image' }).fill('3000')
    await arrived
    await page.waitForTimeout(600)
    // Only the image is green without any blue. Cells hide some of it, so look at a patch.
    const greenness = async () => {
      const [x, y] = await at(0.5, 0.8)
      const patch = await page.screenshot({ clip: { x: x - 20, y: y - 20, width: 40, height: 40 } })
      return page.evaluate(async (bytes) => {
        const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)]))
        const context = new OffscreenCanvas(40, 40).getContext('2d')
        context.drawImage(bitmap, 0, 0, 40, 40)
        const { data } = context.getImageData(0, 0, 40, 40)
        let found = 0
        for (let i = 0; i < data.length; i += 4) if (data[i + 1] > 100 && data[i + 2] < 60) found++
        return found / 1600
      }, [...patch])
    }
    const green = await greenness()
    assert.ok(green > 0.25, `the image should show here, but only ${green} of the patch is green`)
    await shot('7-image')

    // When another image cannot be drawn, the first one is not left in its place
    await copyFile(picture, join(temporary, 'other.png'))
    await page.route('**/api/image', (route) => route.fulfill({ status: 422, json: { detail: 'Broken on purpose' } }))
    await button('Change…').click()
    await page.getByRole('button', { name: /^other\.png/ }).click()
    await pane.getByText('The image cannot be shown. Broken on purpose').waitFor()
    await page.waitForTimeout(600)
    const left = await greenness()
    assert.ok(left < 0.05, `the first image should be gone, but ${left} of the patch is green`)
    await page.unroute('**/api/image')
    await button('Try again').click()
    await pane.getByText('The image cannot be shown').waitFor({ state: 'detached' })

    // Three dimensions, and saving the points
    await pane.getByRole('checkbox', { name: '3D' }).check()
    await shot('8-3d')
    const download = page.waitForEvent('download')
    await pane.locator('.plot[data-ready]').waitFor()
    await pane.getByLabel('Save as CSV').selectOption('plotted')
    const lines = (await readFile(await (await download).path(), 'utf8')).split('\n')
    assert.equal(lines.length, 20_001)
    console.log('every part of the plot works')
  }, { expected: /422/ })
} finally {
  await rm(temporary, { recursive: true, force: true })
}
