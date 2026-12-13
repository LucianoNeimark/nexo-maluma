import {get, put, BlobPreconditionFailedError} from "@vercel/blob"
import {Coordinator, ProtocolError} from "../coordinator.mjs"

// A single private object is the transaction boundary for one trusted team.
// Always read from the origin and guard every replacement with its prior ETag.
// Tests exercise the very same service, in their own object. Never take
// a pathname from a caller. Both spaces require normal authentication.
const storageFor = path => ({
  async load() {
    // Compressed responses carry a weak ETag which cannot guard a write.
    // Use the canonical representation even after the object grows past 1 KiB.
    const entry = await get(path, {access:"private", useCache:false,
      headers:{"Accept-Encoding":"identity"}})
    if (!entry) return {value:null, etag:null}
    if (entry.statusCode!==200 || !entry.blob.etag) throw new ProtocolError(503)
    return {value:await new Response(entry.stream).json(),etag:entry.blob.etag}
  },
  async save(value,etag) {
    try {
      await put(path,JSON.stringify(value),{
        access:"private", contentType:"application/json", addRandomSuffix:false,
        ...(etag ? {ifMatch:etag} : {allowOverwrite:false}),
      })
      return true
    } catch(error) {
      if (error instanceof BlobPreconditionFailedError) return false
      // A concurrent first write can win before this invocation creates the file.
      if (!etag && (await this.load()).etag) return false
      throw error
    }
  }
})

// Keep validation and team traffic entirely separate, including their queues.
// Conditional storage remains authoritative across all Vercel instances.
const services=new Map()
export default async function handler(req,res) {
  res.setHeader("Cache-Control","private, no-store")
  res.setHeader("X-Content-Type-Options","nosniff")
  if(req.method!=="POST") return res.status(405).json({error:"POST required"})
  if(req.headers.origin && req.headers.origin!=="https://nexo-rondas.vercel.app")
    return res.status(403).json({error:"Forbidden"})
  if(req.headers["content-type"]?.split(";")[0]!=="application/json")
    return res.status(415).json({error:"JSON required"})
  if(Number(req.headers["content-length"])>355000) return res.status(413).json({error:"Too large"})
  try {
    const auth = /^Bearer (nx[ow]_[A-Za-z0-9_-]{43})$/.exec(req.headers.authorization || "")
    if(!auth) throw new ProtocolError(401)
    const key=Buffer.from(process.env.NEXO_COORDINATOR_KEY || "","base64url")
    const scope=req.headers["x-nexo-validation"]
    if (scope!==undefined && scope!=="1") throw new ProtocolError(400)
    const validation=scope==="1"
    let service=services.get(validation)
    if (!service || !service.secret.equals(key)) {
      const storage=storageFor(validation ? "nexo/validation-v1.json" : "nexo/team-v1.json")
      service=new Coordinator(storage,key)
      services.set(validation,service)
    }
    const body=req.body
    if(!body || typeof body!=="object" || JSON.stringify(body).length>355000)
      throw new ProtocolError(400)
    // If a proxy drops the validation header, never let the test harness
    // mutate the ordinary team. Its guarded writes require both markers.
    if(body.validation===true && !validation) throw new ProtocolError(400)
    const result=await service.request(auth[1],body)
    if(Buffer.isBuffer(result)) {
      res.setHeader("Content-Type","application/octet-stream")
      res.setHeader("Content-Disposition",'attachment; filename="nexo-lora.f32"')
      return res.status(200).end(result)
    }
    if (validation && body.op==="state") result.validation=true
    return res.status(200).json(result)
  } catch (error) {
    // Do not log request data, authorization material, or provider responses.
    const status=error instanceof ProtocolError ? error.status : 503
    if(status===503) console.error("Coordinator unavailable",error?.constructor?.name)
    return res.status(status).json({error:status===503?"Unavailable":"Request rejected"})
  }
}
