// Local JSON-lines helper for cloud-mlx.py. No listeners, deployment or Blob SDK.
// Only ephemeral in-memory credentials are used. They never leave this process.
import {randomBytes} from "node:crypto"
import {createInterface} from "node:readline"
import {Coordinator} from "../../examples/product/cloud/coordinator.mjs"

let snapshot = null, etag = null, writes = 0
const store = {
  async load() { return {value: structuredClone(snapshot), etag} },
  async save(value, expected) {
    if (expected !== etag) return false
    snapshot = structuredClone(value)
    etag = String(++writes)
    return true
  }
}
// Logical time prevents the six sequential jobs on one GPU from aging peers
// out of the roster. Compute durations come from the real Python worker.
let now = 1_800_000_000_000
const service = new Coordinator(store, randomBytes(32), () => now)
const owner = service.ownerKey()
const {code} = await service.request(owner, {op:"invite"})
const commands = createInterface({input:process.stdin, crlfDelay:Infinity})
for await (const line of commands) {
  try {
    const body = JSON.parse(line)
    // The quality scenario controls latency only. Do not forward a simulated
    // server clock through the coordinator's request protocol.
    const {advanceMs=20}=body
    if(!Number.isSafeInteger(advanceMs) || advanceMs<0) throw Error("clock")
    delete body.advanceMs
    now += advanceMs
    const key = ["state","start"].includes(body.op) ? owner : code
    const result = await service.request(key, body)
    process.stdout.write(JSON.stringify({status:200, result})+"\n")
  } catch (error) {
    process.stdout.write(JSON.stringify({status:error.status || 500})+"\n")
  }
}
