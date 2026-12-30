// Check what people see when their browser cannot draw plots: node e2e/graphics.mjs [SCREENSHOT]
import { chromium } from 'playwright'
import { withApp } from './app.mjs'

// Show which ways of starting a browser can draw on this computer.
const software = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
for (const options of [
  { channel: 'chrome' }, { channel: 'chrome', args: ['--use-angle=default'] },
  { channel: 'chrome', args: software }, { channel: 'chrome', headless: false },
  { channel: 'msedge', headless: false },
]) {
  let answer
  try {
    const browser = await chromium.launch(options)
    try {
      const page = await browser.newPage()
      answer = await page.evaluate(() => {
        const gl = document.createElement('canvas').getContext('webgl2')
        if (!gl) return 'cannot draw'
        return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)
      })
    } finally { await browser.close() }
  } catch (error) { answer = error.message.split('\n')[0] }
  console.log(JSON.stringify(options), answer)
}

await withApp(['--demo', '100'], async (page) => {
  await page.getByText('This browser cannot draw plots').waitFor()
  if (process.argv[2]) await page.screenshot({ path: process.argv[2] })
  await page.getByRole('combobox', { name: 'Plots' }).selectOption({ label: 'Density map' })
  await page.getByRole('button', { name: 'Run' }).click()
  await page.locator('.js-plotly-plot .main-svg').first().waitFor()
}, { graphics: false })
console.log('explained that plots cannot be drawn, and analyses still work')
