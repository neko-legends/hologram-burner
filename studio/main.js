import { studio } from './scene.js'
import { classify, load, slots } from './maps.js'

const $ = selector => document.querySelector(selector)
const canvas = $('#viewport'), pad = $('#pad')
const icons = {
  frame:'M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5m4 0 4-5 3 3 2-2 2 4M8 8h.1',
  down:'M6 9l6 6 6-6',reset:'M3 5v6h6M3 11a9 9 0 1 1 2 7',
  save:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  orbit:'M12 3a9 9 0 1 0 9 9M12 3a4 9 0 1 0 4 9M3 12h18m-4-9h4v4m0-4-6 6',
  sun:'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2',
  layers:'M2 7 12 2l10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5',
  eye:'M1 12Q12-4 23 12 12 28 1 12ZM16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
  wave:'M2 16c6 0 5-12 10-12s4 12 10 12M2 20h20',
  play:'M6 4v16l13-8Z',pause:'M7 5v14m10-14v14',upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5'
}
const svg = key=>`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[key]}"/></svg>`
for(const i of document.querySelectorAll('i')) i.innerHTML = svg(i.dataset.icon)
for(const key of slots){
  $('#slots').insertAdjacentHTML('beforeend',`<label class="slot" data-slot="${key}">
    <canvas width="200" height="200"></canvas><i>${svg('upload')}</i>${key[0].toUpperCase()+key.slice(1)}
    <input id="file-${key}" type="file" accept="image/png,image/jpeg,image/webp"></label>`)
  const input = $(`#file-${key}`)
  input.onchange = ()=>{
    if(input.files.length) enqueue({[key]:input.files[0]})
    input.value = ''
  }
}

const defaults = {mode:'relief', yaw:10, pitch:0, lightX:-.48, lightY:.56, depth:.55, intensity:1, zoom:1, auto:false, invert:false, flip:false, tool:'orbit'}
const ranges = {yaw:[-35,35],pitch:[-24,24],lightX:[-1,1],lightY:[-1,1],depth:[0,1],intensity:[0,2],zoom:[.6,1.6]}
const state = {...defaults,ready:false,sample:'dragon'}
let view, maps = {}, pending = 0, queue = Promise.resolve(), frame, previous, phase
const modes = document.querySelectorAll('[data-mode]')
const percent = x=>`${Math.round(x*100)}%`
function draw(){
  view?.draw(state)
  for(const button of modes) button.setAttribute('aria-pressed',button.dataset.mode===state.mode)
  for(const id of ['orbit','light','auto']) $('#'+id).setAttribute('aria-pressed',id==='auto'?state.auto:state.tool===id)
  canvas.classList.toggle('light',state.tool==='light')
  $('#auto i').innerHTML = svg(state.auto?'pause':'play')
  $('#auto').disabled = state.mode==='flat'
  $('#save').disabled = !state.ready
  $('#angles').textContent = state.mode==='flat'?'Front':`Yaw ${Math.round(state.yaw)}°   Pitch ${Math.round(state.pitch)}°`
  for(const key of ['depth','zoom','intensity']){
    const input = $('#'+key)
    input.value = state[key]
    input.style.setProperty('--percent',percent((input.value-input.min)/(input.max-input.min)))
    input.nextElementSibling.value = key==='intensity'?state[key].toFixed(2)+'×':percent(state[key])
  }
  for(const key of ['invert','flip']) $('#'+key).checked = state[key]
  pad.style.setProperty('--x',`${50+state.lightX*50}%`)
  pad.style.setProperty('--y',`${50-state.lightY*50}%`)
  $('#coords').textContent = `X ${percent(state.lightX)}  Y ${percent(state.lightY)}`
}
function animate(now){
  phase += (now-previous)*.00065
  previous = now
  state.yaw = 35*Math.sin(phase)
  draw()
  frame = requestAnimationFrame(animate)
}
function update(partial){
  for(const [key,value] of Object.entries(partial)){
    if(Object.hasOwn(ranges,key) && Number.isFinite(value)){
      const [min,max] = ranges[key]
      state[key] = Math.min(max,Math.max(min,value))
    } else if(key==='mode' && ['flat','relief','depth','normal'].includes(value)) state.mode=value
    else if(key==='tool' && ['orbit','light'].includes(value)) state.tool=value
    else if(['flip','invert','auto'].includes(key) && typeof value==='boolean') state[key]=value
  }
  if(state.mode==='flat') state.auto = false
  if(!state.auto){ cancelAnimationFrame(frame); frame = null }
  else if(frame==null){
    previous = performance.now()
    phase = Math.asin(state.yaw/35)
    frame = requestAnimationFrame(animate)
  }
  draw()
}
function message(text,bad=false){
  $('#message').textContent = text
  $('#message').classList.toggle('bad',bad)
}
function thumbnails(){
  for(const key of slots){
    const thumb = $(`[data-slot=${key}] canvas`), ctx = thumb.getContext('2d'), image = maps[key]
    ctx.clearRect(0,0,200,200)
    if(image){
      const scale = 200/Math.max(image.width,image.height)
      ctx.save()
      ctx.translate(100,100)
      ctx.scale(scale,-scale)
      ctx.drawImage(image,-image.width/2,-image.height/2)
      ctx.restore()
    }else{
      ctx.font = '26px system-ui'; ctx.fillStyle = '#97a6b8'; ctx.textAlign = 'center'
      ctx.fillText(key==='depth'?'Flat':'Neutral',100,110)
    }
  }
  const primary = maps.color || maps.depth || maps.normal
  $('#size').textContent = `${primary.width} × ${primary.height} px`
}
// Serialize complete transactions in user order, including different picker slots.
function enqueue(batch,name='custom'){
  pending++
  state.ready = false
  $('#save').disabled = true
  message('Loading maps…')
  queue = queue.then(async()=>{
    try {
      const base = name==='custom' && state.sample==='custom' ? maps : {}
      const next = await load(batch,base,view.maxSize)
      view.replace(next)
      for(const [k,image] of Object.entries(maps)) if(next[k]!==image) image.close()
      maps = next
      state.sample = name
      thumbnails()
      message(name==='custom'?'Drop named files together or click a slot':'Drop a set or click a map to replace')
    } catch(error) {
      message(error.message,true)
    } finally {
      pending--
      state.ready = pending===0 && !!Object.keys(maps).length
      $('#sample').value = state.sample
      draw()
    }
  })
  return queue
}
function sample(name){
  if(!['dragon','whale'].includes(name)) throw Error('Unknown sample')
  return enqueue(Object.fromEntries(slots.map(k=>[k,`./samples/${name}/${k}.png`])),name)
}
function drag(element,move){
  let active
  element.onpointerdown = e=>{
    if(active || e.button!==0) return
    element.setPointerCapture(e.pointerId)
    active = {id:e.pointerId,x:e.clientX,y:e.clientY,...state}
    move(e,active)
  }
  element.onpointermove = e=>{ if(active?.id===e.pointerId) move(e,active) }
  element.onlostpointercapture = ()=>{ active = null }
}
drag(canvas,(e,start)=>{
  const dx = (e.clientX-start.x)/canvas.clientWidth, dy = (e.clientY-start.y)/canvas.clientHeight
  if(e.shiftKey || start.tool==='light') update({lightX:start.lightX+dx*2,lightY:start.lightY-dy*2})
  else update({yaw:start.yaw-dx*90,pitch:start.pitch+dy*70,auto:false})
})
drag(pad,e=>{
  const rect = pad.getBoundingClientRect()
  update({lightX:2*(e.clientX-rect.left)/rect.width-1,lightY:1-2*(e.clientY-rect.top)/rect.height})
})
canvas.onwheel = e=>{ e.preventDefault(); update({zoom:state.zoom*Math.exp(-e.deltaY*.001)}) }
canvas.onkeydown = pad.onkeydown = e=>{
  const dx = Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft')
  const dy = Number(e.key==='ArrowUp')-Number(e.key==='ArrowDown')
  if(dx || dy){
    if(e.shiftKey || e.target===pad || state.tool==='light') update({lightX:state.lightX+dx*.05,lightY:state.lightY+dy*.05})
    else update({yaw:state.yaw+dx*2,pitch:state.pitch+dy*2,auto:false})
  }else if(['+','=','-'].includes(e.key)) update({zoom:state.zoom+(e.key==='-'?-.05:.05)})
  else return
  e.preventDefault()
}
for(const key of ['orbit','light']) $('#'+key).onclick = ()=>update({tool:key})
for(const key of ['depth','zoom','intensity']) $('#'+key).oninput = e=>update({[key]:e.target.valueAsNumber})
for(const key of ['flip','invert']) $('#'+key).onchange = e=>update({[key]:e.target.checked})
for(const button of modes) button.onclick = ()=>update({mode:button.dataset.mode})
$('#reset').onclick = ()=>update(defaults)
$('#auto').onclick = ()=>update({auto:!state.auto})
$('#sample').onchange = e=>sample(e.target.value)
$('#save').onclick = ()=>{
  canvas.toBlob(blob=>{
    if(!blob) return message('PNG export failed.',true)
    const link = document.createElement('a')
    link.href = URL.createObjectURL(blob)
    link.download = `lightdesk-${state.sample}-${state.mode}.png`
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  })
}
window.ondragover = e=>{
  e.preventDefault()
  document.querySelectorAll('.drag').forEach(el=>el.classList.remove('drag'))
  ;(e.target.closest('.slot') || $('#maps')).classList.add('drag')
}
window.ondragleave = ()=>document.querySelectorAll('.drag').forEach(el=>el.classList.remove('drag'))
window.ondrop = e=>{
  e.preventDefault()
  window.ondragleave()
  if(!e.dataTransfer.files.length) return
  try { enqueue(classify(e.dataTransfer.files,e.target.closest('.slot')?.dataset.slot)) }
  catch(error){ message(error.message,true) }
}
window.lightdesk = {canvas,get:()=>({...state}),set:partial=>update({auto:false,...partial}),sample}
function unavailable(){
  state.ready = false
  update({auto:false})
  $('#error').textContent = 'WebGL 2 unavailable. Enable hardware acceleration and reload.'
}
if(!canvas.getContext('webgl2',{antialias:true,preserveDrawingBuffer:true})) unavailable()
else {
  view = studio(canvas)
  canvas.addEventListener('webglcontextlost',unavailable)
  new ResizeObserver(draw).observe(canvas)
  sample('dragon')
}
