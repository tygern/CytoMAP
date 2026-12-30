// Start CytoMAP and open it in Chrome.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const backend = fileURLToPath(new URL('../../backend', import.meta.url))

/** Set CYTOMAP_APP to test a packaged app instead of the source. */
async function start(args) {
  const [command, ...before] = process.env.CYTOMAP_APP
    ? [process.env.CYTOMAP_APP]
    : ['uv', 'run', '--project', backend, 'cytomap']
  const folder = await mkdtemp(join(tmpdir(), 'cytomap-start-'))
  const file = join(folder, 'url')
  const app = spawn(command, [...before, ...args, '--no-browser', '--url-file', file], {
    stdio: ['ignore', 'ignore', 'inherit'],
  })
  let stopped = null
  app.on('error', (error) => { stopped = error })
  app.on('exit', (code) => { stopped = new Error(`CytoMAP stopped with code ${code}`) })
  try {
    for (let waited = 0; waited < 90_000; waited += 100) {
      if (stopped) throw stopped
      const url = await readFile(file, 'utf8').catch(() => null)
      if (url) return { app, url }
      await new Promise((resolve) => setTimeout(resolve, 100))
    }
    app.kill()
    throw new Error('CytoMAP did not start')
  } finally {
    await rm(folder, { recursive: true, force: true })
  }
}

export async function withApp(args, test) {
  const { app, url } = await start(args)
  let browser
  try {
    browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=default'] })
    const page = await browser.newPage({ viewport: { width: 1400, height: 850 } })
    page.setDefaultTimeout(8_000)
    const problems = []
    page.on('pageerror', (error) => problems.push(error.message))
    page.on('console', (entry) => entry.type() === 'error' && problems.push(entry.text()))
    await page.goto(url)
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
