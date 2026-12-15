import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
import { readFile } from 'node:fs/promises'

const server = await preview({preview:{host:'127.0.0.1',port:0}})
const url = `http://127.0.0.1:${server.httpServer.address().port}/`
let browser
try {
  browser = await chromium.launch({executablePath:process.env.CHROMIUM || '/usr/lib/chromium/chromium',
    args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']})
  const page = await browser.newPage({viewport:{width:1440,height:900},hasTouch:true})
  const errors = []
  page.on('pageerror',error=>errors.push(String(error)))
  page.on('console',msg=>{ if(msg.type()==='error') errors.push(msg.text()) })
  page.on('requestfailed',req=>errors.push(req.url()))
  page.on('response',res=>{ if(!res.ok()) errors.push(`${res.status()} ${res.url()}`) })
  await page.route('**/*',route=>{
    const req = route.request()
    if(req.url().startsWith(url) && req.method()==='GET') return route.continue()
    errors.push(`unexpected network ${req.url()}`)
    return route.abort()
  })
  const ready = ()=>page.waitForFunction(()=>window.lightdesk?.get().ready)
  const state = ()=>page.evaluate(()=>lightdesk.get())
  const set = patch=>page.evaluate(p=>lightdesk.set(p),patch)
  const capture = async name=>{
    if(process.env.CAPTURES) await page.screenshot({path:`${process.env.CAPTURES}/${name}.png`,fullPage:true})
  }
  // Compare the central artwork, not labels, controls or the surrounding reticle.
  const pixels = ()=>page.evaluate(()=>{
    const c = lightdesk.canvas
    const ctx = document.createElement('canvas').getContext('2d')
    const side = Math.min(c.width,c.height)*.7
    ctx.drawImage(c,(c.width-side)/2,(c.height-side)/2,side,side,0,0,96,96)
    return Array.from(ctx.getImageData(0,0,96,96).data).filter((_,i)=>i%4!==3)
  })
  function changed(label,a,b){
    const diff = a.reduce((sum,v,i)=>sum+Math.abs(v-b[i]),0)/a.length
    console.log(label,'mean RGB delta',diff.toFixed(2))
    assert(diff>2,label)
  }
  async function drag(x,y,x2,y2){
    await page.mouse.move(x,y); await page.mouse.down(); await page.mouse.move(x2,y2); await page.mouse.up()
  }
  await page.goto(url)
  await ready()
  assert.deepEqual(errors,[])
  assert(await page.evaluate(()=>!!lightdesk.canvas.getContext('webgl2')))
  const start = await state(), hero = await pixels()
  assert(hero.filter(n=>n>180).length>hero.length*.25 && Math.min(...hero)<65)
  await capture('dragon')
  await drag(500,400,860,490)
  assert((await state()).yaw<0 && (await state()).pitch>0)
  const orbit = await pixels()
  changed('orbit',hero,orbit)
  await page.click('#light')
  const before = await state()
  await drag(270,230,925,690)
  const after = await state()
  assert.equal(before.yaw,after.yaw); assert.equal(before.pitch,after.pitch)
  assert(after.lightX>0 && after.lightY<0)
  changed('light only',orbit,await pixels())
  await page.click('#reset')
  assert.deepEqual(await state(),start)
  assert.deepEqual(await pixels(),hero)
  await set({yaw:28,depth:0})
  const plane = await pixels()
  await set({depth:1})
  changed('displacement',plane,await pixels())
  await set({invert:true})
  changed('inverted vs plane',plane,await pixels())
  await page.click('#reset')
  for(const mode of ['depth','normal','flat']){
    await page.click(`[data-mode=${mode}]`)
    const image = await pixels()
    changed(mode,hero,image)
    if(mode==='flat'){
      await set({lightX:1,intensity:0,yaw:-24,depth:1})
      assert.deepEqual(await pixels(),image)
    }
  }
  await page.click('#reset')
  await page.click('#auto')
  await page.waitForFunction(()=>lightdesk.get().yaw>11)
  await set({yaw:10})
  assert.deepEqual(await state(),start)
  await page.selectOption('#sample','whale'); await ready()
  assert.equal((await state()).sample,'whale')
  const whale = await pixels()
  changed('sample',hero,whale)
  await page.setViewportSize({width:1280,height:720})
  await capture('whale')
  assert(await page.evaluate(()=>document.querySelector('aside').scrollHeight<=document.querySelector('aside').clientHeight))
  const download = page.waitForEvent('download')
  await page.click('#save')
  const png = await readFile(await (await download).path())
  assert.equal(png.toString('ascii',1,4),'PNG')
  assert.equal(png.readUInt32BE(16),await page.evaluate(()=>lightdesk.canvas.width))
  await page.mouse.move(450,330)
  await page.mouse.wheel(0,-110)
  await page.waitForFunction(()=>lightdesk.get().zoom>1)
  await page.click('#reset')
  const pick = async (key,file)=>{ await page.setInputFiles(`#file-${key}`,file); await ready() }
  await pick('normal','public/samples/dragon/normal.png')
  assert.equal((await state()).sample,'custom')
  const neutral = await pixels()
  await pick('color','public/samples/dragon/color.png')
  const custom = await pixels()
  changed('custom color',neutral,custom)
  await set({depth:0})
  assert.deepEqual(await pixels(),custom,'no stale sample depth')
  await set({depth:.55})
  await pick('depth','public/samples/dragon/depth.png')
  const complete = await pixels()
  changed('custom depth',custom,complete)
  await pick('color',{name:'broken.png',mimeType:'image/png',buffer:Buffer.from('\x89PNG\r\n\x1a\n','latin1')})
  assert.match(await page.textContent('#message'),/Cannot decode/)
  assert.deepEqual(await pixels(),complete)
  await pick('depth',{name:'wide.png',mimeType:'image/png',buffer:png})
  assert.match(await page.textContent('#message'),/Aspect mismatch/)
  assert.deepEqual(await pixels(),complete)
  await page.evaluate(async()=>{
    const dataTransfer = new DataTransfer()
    for(const key of ['normal','depth','color']){
      const blob = await (await fetch(`./samples/whale/${key}.png`)).blob()
      dataTransfer.items.add(new File([blob],`study_${key}.png`,{type:blob.type}))
    }
    lightdesk.canvas.dispatchEvent(new DragEvent('drop',{dataTransfer,bubbles:true}))
  })
  await ready()
  const dropped = await pixels()
  changed('smart drop',complete,dropped)
  await page.evaluate(()=>Promise.all([lightdesk.sample('dragon'),lightdesk.sample('whale')]))
  assert.equal((await state()).sample,'whale')
  assert.deepEqual(await pixels(),dropped)
  // Reuse the rectangular viewport at two resolutions and across raster formats.
  await pick('color',{name:'wide.png',mimeType:'image/png',buffer:png})
  const wide = await pixels()
  for(const [key,format] of [['depth','jpeg'],['normal','webp']]){
    const data = await page.evaluate(type=>{
      const c = document.createElement('canvas')
      c.width = lightdesk.canvas.width/2; c.height = lightdesk.canvas.height/2
      c.getContext('2d').drawImage(lightdesk.canvas,0,0,c.width,c.height)
      return c.toDataURL(type).split(',')[1]
    },`image/${format}`)
    await pick(key,{name:`map.${format}`,mimeType:`image/${format}`,buffer:Buffer.from(data,'base64')})
    assert.doesNotMatch(await page.textContent('#message'),/mismatch|Invalid|Cannot/)
  }
  changed('rectangular JPEG + WebP',wide,await pixels())
  await page.setViewportSize({width:390,height:844})
  await page.evaluate(()=>lightdesk.sample('dragon'))
  await capture('phone')
  assert(await page.evaluate(()=>document.documentElement.scrollWidth===390 && lightdesk.canvas.clientHeight>330))
  await page.tap('#light')
  assert.equal((await state()).tool,'light')
  await page.locator('#pad').tap({position:{x:280,y:60}})
  assert((await state()).lightX>.4)
  await page.focus('#viewport'); await page.keyboard.press('ArrowLeft')
  assert((await state()).lightX<.56)
  await page.addInitScript(()=>{
    const get = HTMLCanvasElement.prototype.getContext
    HTMLCanvasElement.prototype.getContext = function(type,...args){
      return type==='webgl2' ? null : get.call(this,type,...args)
    }
  })
  await page.reload()
  assert.match(await page.textContent('#error'),/WebGL 2 unavailable/)
  assert.equal((await state()).ready,false)
  assert.deepEqual(errors,[])
  console.log('PASS: WebGL, reset, auto, flat invariance, PNG, file transactions, desktop + phone, no console/page/network errors')
} finally {
  await browser?.close()
  await server.close()
}
