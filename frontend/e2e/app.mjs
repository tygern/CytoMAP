// Start CytoMAP and open it in Chrome.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const backend = fileURLToPath(new URL('../../backend', import.meta.url))

/** Set CYTOMAP_APP to test a packaged app instead of the source. */
function start(args) {
  const [command, ...before] = process.env.CYTOMAP_APP
    ? [process.env.CYTOMAP_APP]
    : ['uv', 'run', '--project', backend, 'cytomap']
  const app = spawn(command, [...before, ...args, '--no-browser'], {
    stdio: ['ignore', 'pipe', 'inherit'],
  })
  const url = new Promise((resolve, reject) => {
    let output = ''
    app.stdout.on('data', (data) => {
      output += data
      const found = output.match(/http:\S+/)
      if (found) resolve(found[0])
    })
    app.on('error', reject)
    app.on('exit', () => reject(new Error(`CytoMAP exited early: ${output}`)))
  })
  return { app, url }
}

export async function withApp(args, test) {
  const { app, url } = start(args)
  let browser
  try {
    const address = await url
    browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=default'] })
    const page = await browser.newPage({ viewport: { width: 1400, height: 850 } })
    page.setDefaultTimeout(8_000)
    const problems = []
    page.on('pageerror', (error) => problems.push(error.message))
    page.on('console', (entry) => entry.type() === 'error' && problems.push(entry.text()))
    await page.goto(address)
    await test(page)
    assert.deepEqual(problems, [])
  } finally {
    await browser?.close()
    app.kill()
  }
}

/** Outline the middle of the plot and return how many cells it holds. */
export async function outlineCells(page) {
  const box = await page.locator('.pane:visible .canvas').boundingBox()
  await page.getByRole('button', { name: 'Draw outline', exact: true }).click()
  for (const [x, y] of [[0.3, 0.3], [0.7, 0.32], [0.72, 0.7], [0.32, 0.68]]) {
    await page.mouse.click(box.x + x * box.width, box.y + y * box.height)
    // deck.gl waits this long to rule out a double click.
    await page.waitForTimeout(350)
  }
  await page.getByRole('button', { name: 'Finish outline' }).click()
  const status = page.getByRole('status').filter({ hasText: '%' })
  await status.waitFor()
  return Number((await status.innerText()).split(' ')[0].replaceAll(',', ''))
}
