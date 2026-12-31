/** Count what a gate would hold, before it is saved. */
import { useEffect, useState } from 'react'
import { describeError, previewGate, type NewGate } from '../api'
import type { Choices } from './useChoices'
import { caughtUp, type Workspace } from './workspace'

export function useGateCount(
  workspace: Workspace, { samples, ids }: Choices, gate: Omit<NewGate, 'samples' | 'name' | 'replace' | 'revision'>, asking: boolean,
) {
  const { project } = workspace
  const [count, setCount] = useState<{ question: string; answer: { inside: number; total: number } | string } | null>(null)
  // Count again after anything that changes which cells the gate would hold.
  const question = asking ? JSON.stringify([gate, ids, project.revision]) : ''
  useEffect(() => {
    if (!question) return
    let current = true
    const timer = setTimeout(() => {
      Promise.all(samples.map((s) => previewGate(s.id, { ...gate, revision: project.revision }))).then((found) => current && setCount({
        question,
        answer: { inside: found.reduce((n, r) => n + r.inside, 0), total: found.reduce((n, r) => n + r.total, 0) },
      }), async (reason) => {
        if (current && !await caughtUp(reason, workspace)) setCount({ question, answer: describeError(reason) })
      })
    }, 100)
    return () => { current = false; clearTimeout(timer) }
  }, [question]) // eslint-disable-line react-hooks/exhaustive-deps
  return question && count?.question === question ? count.answer : null
}
