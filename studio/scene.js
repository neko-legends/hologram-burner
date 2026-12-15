import * as T from 'three'

// Screen-space reticle: stays fixed when the perspective camera moves.
const backdrop = `
uniform vec2 resolution;
void main(){
  float scale = min(resolution.x,resolution.y);
  vec2 p = (gl_FragCoord.xy - .5*resolution) / scale;
  float r = length(p);
  vec3 c = vec3(.036,.052,.085);
  c += vec3(.06,.115,.145)*exp(-5.*dot(p+.13,p+.13));
  c += vec3(.075,.05,.135)*exp(-7.*dot(p-.18,p-.18));
  float angle = atan(p.y,p.x);
  float ticks = abs(fract(angle*28.64789+.5)-.5)*r*.03491;
  float ring = min(abs(r-.427),abs(r-.56));
  float longTick = step(.45,fract(angle*2.864789+.5))*step(fract(angle*2.864789+.5),.55);
  float lines = 1.-smoothstep(.0,1.15,ring*scale);
  lines += (1.-smoothstep(.0,1.15,ticks*scale))*step(abs(r-.437),.004+.006*longTick);
  gl_FragColor = vec4(c + lines*vec3(.08,.112,.13),1.);
}`

const vertexShader = `
uniform sampler2D heights;
uniform float travel;
varying vec2 st;
varying vec3 point;
void main(){
  st = uv;
  point = position;
  // Smooth steep steps over a few grid cells, not a fixed number of source pixels.
  float lod = max(0.,log2(float(max(textureSize(heights,0).x,textureSize(heights,0).y))/96.));
  point.z = (textureLod(heights,uv,lod).r-.5)*travel;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(point,1.);
}`

const fragmentShader = `
uniform sampler2D colorMap, heights, normals;
uniform bool flipGreen, invertDepth;
uniform int mode;
uniform vec3 lamp;
uniform float power;
varying vec2 st;
varying vec3 point;
void main(){
  vec4 art = texture2D(colorMap,st);
  if (art.a < .01) discard;
  vec3 n = texture2D(normals,st).rgb*2.-1.;
  if (flipGreen) n.y *= -1.;
  if(mode==2){
    float d = texture2D(heights,st).r;
    gl_FragColor = vec4(vec3(invertDepth ? 1.-d : d),art.a);
    return;
  }
  if(mode==3){ gl_FragColor = vec4(n*.5+.5,art.a); return; }
  if(mode==1){
    vec3 delta = lamp-point;
    vec3 L = normalize(delta);
    vec3 V = normalize(cameraPosition-point);
    n = normalize(n);
    float diffuse = max(0.,dot(n,L));
    float spec = pow(max(0.,dot(n,normalize(L+V))),24.);
    float flux = power*1.65/(1.+.32*dot(delta,delta));
    vec3 key = vec3(1.,.91,.8)*flux;
    vec3 lit = art.rgb*(vec3(.42,.47,.57)+key*diffuse)+.055*key*spec;
    // Soft shoulder to keep highlights in pale hair distinct.
    vec3 excess = max(lit-.78,0.);
    art.rgb = min(lit,vec3(.78))+excess/(1.+excess/.22);
  }
  gl_FragColor = art;
  #include <colorspace_fragment>
}`

export function studio(canvas) {
  const renderer = new T.WebGLRenderer({ canvas, antialias:true, preserveDrawingBuffer:true })
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(22,1,.1,20)
  const resolution = new T.Vector2()
  const background = new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
    uniforms:{resolution:{value:resolution}},depthWrite:false,depthTest:false,
    vertexShader:'void main(){ gl_Position=vec4(position.xy,0.,1.); }',fragmentShader:backdrop
  }))
  background.frustumCulled = false
  scene.add(background)
  const uniforms = Object.fromEntries(['colorMap','heights','normals','travel','flipGreen','invertDepth','mode','lamp','power'].map(k=>[k,{value:null}]))
  const material = new T.ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent:true, side:T.DoubleSide, forceSinglePass:true })
  let mesh, width, height, hasDepth
  function replace(maps) {
    hasDepth = !!maps.depth
    const image = maps.color || maps.depth || maps.normal
    const unit = 2 / Math.max(image.width,image.height)
    width = image.width*unit
    height = image.height*unit
    const grid = new T.PlaneGeometry(width,height,Math.ceil(width*192),Math.ceil(height*192))
    if(mesh){ scene.remove(mesh); mesh.geometry.dispose() }
    mesh = new T.Mesh(grid,material)
    scene.add(mesh)
    function bind(key,bitmap,neutral) {
      const texture = bitmap ? new T.Texture(bitmap) : new T.DataTexture(new Uint8Array([...neutral,255]),1,1)
      if(key==='colorMap') texture.colorSpace = T.SRGBColorSpace
      texture.needsUpdate = true
      uniforms[key].value?.dispose()
      uniforms[key].value = texture
    }
    bind('colorMap',maps.color,[205,210,218])
    bind('heights',maps.depth,[128,128,128])
    bind('normals',maps.normal,[128,128,255])
  }
  function draw(s){
    if(!mesh) return
    const w = canvas.clientWidth, h = canvas.clientHeight
    const dpr = Math.min(devicePixelRatio,2)
    if(!w || !h) return
    if(canvas.width!==Math.floor(w*dpr) || canvas.height!==Math.floor(h*dpr)){
      renderer.setSize(w*dpr,h*dpr,false)
      renderer.getDrawingBufferSize(resolution)
    }
    camera.aspect = w/h
    const inset = matchMedia('(max-width:850px)').matches ? 108 : 98
    const span = Math.max(width/camera.aspect/.94,height/Math.max(.5,1-inset/h))
    const distance = 5.5
    camera.zoom = 2*distance*Math.tan(T.MathUtils.degToRad(camera.fov/2))*s.zoom/span
    camera.updateProjectionMatrix()
    camera.position.set(0,0,distance)
    if(s.mode!=='flat') camera.position.applyEuler(new T.Euler(-T.MathUtils.degToRad(s.pitch),T.MathUtils.degToRad(s.yaw),0,'YXZ'))
    camera.lookAt(0,0,0)
    uniforms.mode.value = ['flat','relief','depth','normal'].indexOf(s.mode)
    uniforms.travel.value = hasDepth && s.mode==='relief' ? (s.invert ? -1 : 1)*s.depth*.68 : 0
    uniforms.flipGreen.value = s.flip
    uniforms.invertDepth.value = s.invert
    uniforms.power.value = s.intensity
    uniforms.lamp.value = new T.Vector3(s.lightX*1.55,s.lightY*1.55,1.28)
    renderer.render(scene,camera)
  }
  return {replace,draw,maxSize:renderer.capabilities.maxTextureSize}
}
