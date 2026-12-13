// Offline protocol tests. Two independent coordinator instances share one CAS store.
import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { Coordinator } from '../../examples/product/cloud/coordinator.mjs'

const revision = 'a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3'
const ids = ['a'.repeat(32), 'b'.repeat(32)]
const start = {op: 'start', rounds: 2, target: 36}
const denied = err => [401, 403].includes(err.status)
const poll = id => ({op: 'poll', id, revision})
const result = (id, job, metrics) => ({
  op: 'result', id, lease: job.lease, seconds: 1, loss: .5, ...metrics,
})

class Store {
  value = null
  etag = null
  writes = 0
  conflicts = 0

  async load() {
    return {value: structuredClone(this.value), etag: this.etag}
  }

  async save(value, etag) {
    if (etag !== this.etag) {
      this.conflicts++
      return false
    }
    this.value = structuredClone(value)
    this.etag = String(++this.writes)
    return true
  }
}

function cluster() {
  let now = Date.UTC(2026, 11, 13)
  const store = new Store()
  const secret = Buffer.alloc(32, 42)
  const services = ids.map(() => new Coordinator(store, secret, () => now))
  const key = services[0].ownerKey()
  const owner = body => services[0].request(key, body)
  return {store, services, owner, advance: ms => { now += ms }}
}

test('anonymous callers cannot operate the group and an invitation grants no owner actions', async () => {
  const {services: [server], owner} = cluster()
  await assert.rejects(server.request('', {op: 'state'}), denied)
  await assert.rejects(server.request('', poll(ids[0])), denied)
  const {code} = await owner({op: 'invite'})
  assert.match(code, /^nxw_[A-Za-z0-9_-]{43}$/)
  for (const action of [{op: 'invite'}, start, {op: 'stop'}, {op: 'revoke'}]) {
    await assert.rejects(server.request(code, action), denied)
  }
  assert.equal((await server.request(code, poll(ids[0]))).job, null)
  const state = await owner({op: 'state'})
  assert.equal(state.status, 'idle')
  assert.ok(!JSON.stringify(state).includes(code))
  await owner({op: 'revoke'})
  await assert.rejects(server.request(code, poll(ids[0])), denied)
  const next = await owner({op: 'invite'})
  assert.notEqual(next.code, code)
  await assert.rejects(server.request(code, poll(ids[0])), denied)
  assert.equal((await server.request(next.code, poll(ids[0]))).job, null)
})

test('Play can wait for a node and Stop invalidates the outstanding evaluation', async () => {
  const {services: [server], owner} = cluster()
  const {code} = await owner({op: 'invite'})
  const queued = await owner(start)
  assert.equal(queued.queued, true)
  assert.deepEqual(queued.history, [])
  const {job} = await server.request(code, poll(ids[0]))
  assert.equal(job.kind, 'evaluate')
  assert.equal(job.round, 0)
  const stopped = await owner({op: 'stop'})
  assert.equal(stopped.status, 'stopped')
  assert.equal(stopped.reason, 'stopped')
  await assert.rejects(server.request(code, result(ids[0], job, {correct: 13})), {status: 409})
  assert.equal((await owner({op: 'state'})).history.length, 0)
})

function adapter(value) {
  const word = Buffer.alloc(4)
  word.writeFloatLE(value)
  return Buffer.alloc(65536 * 4, word).toString('base64')
}

// Give every example a distinct contribution. Whatever the partition sizes,
// the global update must equal the mean over all 160 examples, once each.
const contribution = i => (i + 1) / 16384
// This integration suite includes the real corpus. Keep the state-machine
// suite independent of filesystem inputs for the isolated runner.
const corpus = readFileSync(new URL('../../data/train.jsonl',import.meta.url),'utf8')
  .trim().split('\n').map(JSON.parse)
const allIndices = Array.from({length: 160}, (_, i) => i)
const average = indices => indices.reduce((sum, i) => sum + contribution(i), 0) / indices.length

async function train(scores) {
  const {services, owner, store, advance} = cluster()
  const {code} = await owner({op: 'invite'})
  const request = (n, body) => services[n].request(code, body)
  const polls = () => Promise.all(ids.map((id, n) => request(n, poll(id))))
  await polls()
  assert.equal((await owner({op: 'state'})).nodes.length, 2)
  const initial = await owner(start)
  const seen = new Map()
  const evaluated = []
  const leases = new Set()
  let lastResult
  for (let turn = 0; turn < 340; turn++) {
    const state = await owner({op: 'state'})
    assert.equal(state.run, initial.run)
    if (state.status === 'completed') {
      assert.ok(store.conflicts > 0, 'concurrent writes should have raced on the same etag')
      assert.deepEqual(evaluated, scores.map((_, round) => round))
      assert.deepEqual(state.history.map(h => [h.round, h.correct, h.total]),
                       scores.map((correct, round) => [round, correct, 40]))
      for (let round = 1; round < scores.length; round++) {
        assert.deepEqual(seen.get(round).sort((a, b) => a - b), allIndices)
      }
      await assert.rejects(request(...lastResult), {status: 409})
      assert.deepEqual((await owner({op: 'state'})).history, state.history)
      return state
    }
    const replies = await polls()
    const pending = []
    for (const [n, {job}] of replies.entries()) {
      if (!job) continue
      assert.match(job.lease, /^[0-9a-f]{32}$/)
      assert.ok(!leases.has(job.lease), 'only one worker may own a lease')
      leases.add(job.lease)
      const {round, indices} = job
      let update
      if (job.kind === 'evaluate') {
        evaluated.push(round)
        if (round > 0) {
          const weights = Buffer.from(job.adapter, 'base64')
          assert.equal(weights.length, 65536 * 4)
          assert.ok(Math.abs(weights.readFloatLE() - average(allIndices)) < 1e-6)
        }
        update = {correct: scores[round]}
      } else {
        assert.equal(job.kind, 'train')
        assert.equal(round, evaluated.length)
        assert.ok(indices.length > 0)
        const counts = Object.values(Object.groupBy(indices, i => corpus[i].label))
        assert.equal(counts.length, 4)
        assert.ok(counts.every(group => group.length === indices.length/4))
        if (!seen.has(round)) seen.set(round, [])
        seen.get(round).push(...indices)
        update = {adapter: adapter(average(indices))}
      }
      pending.push([n, result(ids[n], job, update)])
    }
    advance(1000)
    const receipts = await Promise.all(pending.map(args => request(...args)))
    for (const receipt of receipts) assert.equal(receipt.accepted, true)
    if (pending.length) lastResult = pending.at(-1)
  }
  assert.fail('The group never completed training')
}

test('two concurrent workers cover every example exactly once and stop at the goal', async () => {
  const state = await train([13, 36])
  assert.equal(state.reason, 'goal')
  assert.equal(state.available, true)
})

test('when the target is missed, training stops at the round limit', async () => {
  const state = await train([13, 29, 32])
  assert.equal(state.reason, 'limit')
})
