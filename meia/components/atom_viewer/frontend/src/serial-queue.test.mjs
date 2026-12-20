import assert from "node:assert/strict"
import test from "node:test"

import { createSerialQueue } from "./serial-queue.mjs"


function deferred() {
  let resolve
  const promise = new Promise(done => {
    resolve = done
  })
  return {promise, resolve}
}


test("serial queue runs tasks in submission order without overlap", async () => {
  const queue = createSerialQueue()
  const events = []
  const first = deferred()
  const secondStarted = deferred()
  let releaseSecond
  const secondGate = new Promise(resolve => {
    releaseSecond = resolve
  })

  const firstRun = queue.run(async () => {
    events.push("first start")
    await first.promise
    events.push("first end")
  })
  const secondRun = queue.run(async () => {
    events.push("second start")
    secondStarted.resolve()
    await secondGate
    events.push("second end")
  })
  const thirdRun = queue.run(() => {
    events.push("third")
  })

  await Promise.resolve()
  assert.deepEqual(events, ["first start"])

  first.resolve()
  await firstRun
  await secondStarted.promise
  assert.deepEqual(events, ["first start", "first end", "second start"])

  let settled = false
  const settledPromise = queue.settled().then(() => {
    settled = true
  })
  releaseSecond()
  await Promise.all([secondRun, thirdRun, settledPromise])
  assert.equal(settled, true)
  assert.deepEqual(events, ["first start", "first end", "second start", "second end", "third"])
})


test("a failed task rejects its own promise but keeps the queue usable", async () => {
  const queue = createSerialQueue()
  const calls = []

  await assert.rejects(
    queue.run(() => {
      calls.push("failing")
      throw new Error("hide failed")
    }),
    /hide failed/,
  )
  const following = queue.run(() => {
    calls.push("following")
  })

  await assert.rejects(
    queue.run(() => {
      throw new Error("late failure")
    }),
    /late failure/,
  )

  await following
  await queue.settled()
  assert.deepEqual(calls, ["failing", "following"])
})


test("settled waits for pending work and resolves on an idle queue", async () => {
  const idle = createSerialQueue()
  await idle.settled()

  const queue = createSerialQueue()
  const gate = deferred()
  let finished = false
  const pending = queue.run(async () => {
    await gate.promise
    finished = true
  })

  let settled = false
  const settledPromise = queue.settled().then(() => {
    settled = true
  })
  await Promise.resolve()
  assert.equal(settled, false)
  assert.equal(finished, false)

  gate.resolve()
  await Promise.all([pending, settledPromise])
  assert.equal(finished, true)
  assert.equal(settled, true)
})
