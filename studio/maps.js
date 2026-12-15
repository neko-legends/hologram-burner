export const slots = ['color','depth','normal']

export function classify(files,slot){
  const batch = {}
  for(const file of files){
    const tags = slots.filter(k=>file.name.toLowerCase().includes(k))
    const key = files.length===1 && slot ? slot : tags.length===1 ? tags[0] : null
    if(!key || batch[key]) throw Error('Use distinct color, depth and normal names or drop one file on a slot.')
    batch[key] = file
  }
  return batch
}

async function decode(source,key,maxSize){
  const blob = typeof source==='string' ? await fetch(source).then(response=>{
    if(!response.ok) throw Error(`Cannot load ${key} sample (${response.status}).`)
    return response.blob()
  }) : source
  const bytes = new Uint8Array(await blob.slice(0,12).arrayBuffer())
  const magic = String.fromCharCode(...bytes)
  if(!magic.startsWith('\x89PNG\r\n\x1a\n') && !magic.startsWith('\xff\xd8\xff') &&
    !(magic.startsWith('RIFF') && magic.endsWith('WEBP'))) throw Error(`Invalid ${key}: choose PNG, JPEG or WebP.`)
  let image
  try {
    image = await createImageBitmap(blob, { imageOrientation:'flipY', premultiplyAlpha:'none', colorSpaceConversion:key==='color'?'default':'none' })
  } catch (error) {
    throw Error(`Cannot decode ${key}. Check the image file.`,{cause:error})
  }
  if(Math.max(image.width,image.height)>maxSize){
    image.close()
    throw Error(`${key} exceeds the GPU limit (${maxSize} px per side).`)
  }
  return image
}

// Decode concurrently; an invalid set never partially replaces the displayed one.
export async function load(batch,base,maxSize){
  const keys = Object.keys(batch)
  const results = await Promise.allSettled(keys.map(k=>decode(batch[k],k,maxSize)))
  const next = {...base}
  try {
    results.forEach((result,i)=>{
      if(result.status==='rejected') throw result.reason
      next[keys[i]] = result.value
    })
    const images = Object.values(next)
    const aspects = images.map(m=>m.width/m.height)
    if(Math.max(...aspects)/Math.min(...aspects)>1.01) throw Error('Aspect mismatch. Match the proportions or drop a new set together.')
    return next
  } catch(error) {
    for(const result of results) if(result.status==='fulfilled') result.value.close()
    throw error
  }
}
