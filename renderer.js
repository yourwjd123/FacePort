/* FacePort M3.1 · local preview. The source triangle order is the GLB import order.
   Picking, visibility and display share one transform and the same alpha cutoff.
   The swing preview only deforms GPU vertices. No edit or export uses that pose. */
'use strict'
function renderer(canvas,ink,left){
  const gl=canvas.getContext('webgl2',{antialias:true,preserveDrawingBuffer:true})
  const ctx=ink.getContext('2d')
  if(!gl){
    $('feedback').textContent='需要 WebGL 2。请开启浏览器硬件加速，重启 Edge 后再试。'
    throw Error('WebGL 2 不可用')
  }
  const program=gl.createProgram()
  function shader(stage,code){
    const sh=gl.createShader(stage)
    gl.shaderSource(sh,'#version 300 es\n'+code)
    gl.compileShader(sh)
    check(gl.getShaderParameter(sh,gl.COMPILE_STATUS),gl.getShaderInfoLog(sh))
    gl.attachShader(program,sh)
    gl.deleteShader(sh)
  }
  shader(gl.VERTEX_SHADER,`
    layout(location=0) in vec3 p;
    layout(location=1) in vec3 n;
    layout(location=2) in vec2 uv;
    layout(location=3) in float mark;
    layout(location=4) in vec4 influence;
    layout(location=5) in vec4 bones;
    uniform vec4 pose;
    uniform vec2 zoom;
    uniform vec3 center;
    uniform int kind;
    uniform float clipScale;
    uniform bool swinging;
    uniform mat4 joint[16];
    uniform highp sampler2D assignment;
    uniform bool zones,trimEnds;
    uniform highp float cutSlope;
    uniform bool signedCut;
    uniform vec4 cutKnots[12];
    out float cutDistance;
    out vec3 pos, normal;
    out vec2 tex;
    out float bandMask, mobility;
    flat out int faceId, hairTag;
    vec3 rot(vec3 v){
      float x=pose.x*v.x+pose.y*v.z;
      float z=-pose.y*v.x+pose.x*v.z;
      return vec3(x,pose.z*v.y-pose.w*z,pose.w*v.y+pose.z*z);
    }
    void main(){
      vec3 vertex=p, norm=n;
      faceId=0;hairTag=0;mobility=0.;cutDistance=0.;
      if(kind==0){
        int id=gl_VertexID/3;
        faceId=id+1;
        hairTag=int(255.*texelFetch(assignment,ivec2(id%2048,id/2048),0).r+.5);
        if(zones){
          // Match geometry.height at each source vertex. Interpolating the signed
          // distance on each triangle gives the same edge crossings as geometry.split.
          float z=p.z+.045;
          float a=z==0.?(p.x==0.?0.:sign(p.x)*3.):atan(p.x,z)*1.9098593171;
          float t=mod(a,12.),d=fract(t),r=1.-d;
          vec4 k=cutKnots[int(t)%12];
          float h=k.x*(1.+2.*d)*r*r+k.y*(3.-2.*d)*d*d+k.z*d*r*r-k.w*d*d*r;
          cutDistance=(signedCut?mark:p.y)-h+cutSlope*z;
          if(abs(cutDistance)<1.e-6)cutDistance=1.e-6;
        }
      }else if(kind==3){
        mat4 mixPose=mat4(0.);
        for(int i=0;i<4;i++){
          int j=clamp(int(bones[i]),0,15);
          if(j!=15)mobility+=influence[i];
          if(swinging)mixPose+=joint[j]*influence[i];
        }
        if(swinging){
          vertex=(mixPose*vec4(p,1.)).xyz;
          norm=mat3(mixPose)*n;
        }
      }
      pos=rot(vertex-center);
      gl_Position=vec4(zoom*pos.xy,-pos.z*clipScale,1.);
      normal=rot(norm);tex=uv;bandMask=mark;
    }`)
  shader(gl.FRAGMENT_SHADER,`
    precision highp float;
    precision highp int;
    in vec3 pos,normal;
    in vec2 tex;
    in float bandMask,mobility;
    in float cutDistance;
    uniform bool zones,trimEnds;
    flat in int faceId,hairTag;
    uniform sampler2D img,occlusionTex,normalTex;
    uniform int kind,isolated;
    uniform bool white,band,weight,material,splitColor,probe,ghost,diagnostic;
    uniform vec3 lamp;
    layout(location=0) out vec4 col;
    layout(location=1) out vec4 identity;
    vec3 encoded(int i){return vec3(i&255,(i>>8)&255,(i>>16)&255)/255.;}
    vec3 tangentNormal(vec3 N){
      // The atlas is top-down, game UVs are bottom-up. Decode AG normals.
      vec3 dp=dFdx(pos),dq=dFdy(pos);
      vec2 st=vec2(tex.x,1.-tex.y);
      vec2 a=dFdx(st),b=dFdy(st);
      vec2 delta=texture(normalTex,tex).ag*2.-1.;
      float det=a.x*b.y-b.x*a.y;
      vec3 T=(dp*b.y-dq*a.y)*sign(det);
      T-=N*dot(N,T);
      if(abs(det)<1.e-13 || dot(T,T)<1.e-22)return N;
      T=normalize(T);
      vec3 B=cross(N,T);
      B*=sign(dot(B,dq*a.x-dp*b.x)*det);
      return normalize(T*delta.x+B*delta.y+N*sqrt(max(.0001,1.-dot(delta,delta))));
    }
    void main(){
      bool hair=(hairTag&1)==1;
      vec4 base=texture(img,tex);
      if((isolated==1&&hair)||(isolated==2&&!hair)||base.a<.5)discard;
      if(probe){
        col=vec4(encoded(int(round(gl_FragCoord.z*16777215.))),1.);
        identity=vec4(encoded(faceId),1.);
        return;
      }
      vec3 N=normalize(normal);
      float ao=1.;
      if(material && (kind==1||kind==2) && !white){
        vec2 occ=texture(occlusionTex,tex).rg;
        ao=clamp(1.+dot(occ-vec2(184.,244.)/255.,vec2(.63,.29)),.62,1.12);
        if(kind==1)N=tangentNormal(N);
      }
      float light=length(lamp)<.01?1.:max(.22,.68+.39*dot(N,normalize(lamp)))*ao;
      vec3 c=white?vec3(.84,.85,.88):base.rgb;
      c=mix(c*light,diagnostic?vec3(1.,.52,.15):vec3(.12,.85,.76),diagnostic?.79*bandMask:band?.52*bandMask:0.);
      if(kind==3&&weight){
        vec3 palette=mix(vec3(.12,.36,.89),vec3(.12,.88,.73),smoothstep(0.,.52,mobility));
        c=mix(palette,vec3(1.,.49,.14),smoothstep(.49,1.,mobility))*(.73+.27*light);
      }
      if(kind==0){
        if(zones){
          float w=max(fwidth(cutDistance),1.e-7);
          if(hair)c=mix(c,vec3(.10,.81,.69),.24);
          if(!hair||trimEnds){
            float value=dot(c,vec3(.2126,.7152,.0722));
            if(cutDistance<0.)c=vec3(.15,.19,.23)+value*.33;
            c=mix(c,vec3(.98,.72,.34),1.-smoothstep(.45,1.25,abs(cutDistance)/w));
          }
        }
        if(splitColor)c=mix(c,hair?vec3(.14,.89,.76):vec3(.96,.64,.45),.66)*(.78+.22*light);
        int brush=hairTag>>1;
        if(brush!=0)c=mix(c,brush==1?vec3(.06,1.,.76):brush==2?vec3(1.,.54,.23):vec3(.64,.68,1.),.90);
      }
      col=vec4(c,ghost?.27:1.);
      identity=vec4(0.);
    }`)
  gl.linkProgram(program)
  check(gl.getProgramParameter(program,gl.LINK_STATUS),gl.getProgramInfoLog(program))
  gl.useProgram(program)
  gl.enable(gl.DEPTH_TEST)
  const units={}
  const uni=k=>units[k]??(units[k]=gl.getUniformLocation(program,k))
  const bind=(slot,t)=>{
    gl.activeTexture(gl.TEXTURE0+slot)
    gl.bindTexture(gl.TEXTURE_2D,t)
  }
  for(const [i,k] of ['img','assignment','occlusionTex','normalTex'].entries())gl.uniform1i(uni(k),i)
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v))
  let meshes=[],textures=[],maps=[],revision=0,owner=null
  let yaw=0,pitch=0,scale=.34,center=[0,.25,0],W=0,H=0,S=0,clipScale=.1
  let points=[],paths=[],cursor=null,shot=null,palette=null,labels=null
  let anim=0,frameStarted=0,lastProbe='',scene=0,requestId=0
  const hairView=()=>left?(seedPicking&&kind==='hair'?'hide':$('sourceHair').value):'solid'
  const diagnosing=()=>!left&&!dirty&&diagnosticView!==''&&!!meta?.diagnostics
  const painting=()=>left&&brushMode!=='off'
  const swing=()=>!left&&meshes.length===3&&$('hair').checked&&$('swing').checked
  const redraw=()=>{
    if(!requestId)requestId=requestAnimationFrame(()=>{requestId=0;render()})
  }
  function graphError(){
    const code=gl.getError()
    if(code!==gl.NO_ERROR)throw Error(code===gl.OUT_OF_MEMORY?'预览显存不足，请先关闭其他三维页面或降低模型贴图分辨率。':'WebGL 绘制失败，请重试（'+code+'）')
  }

  function dispose(b){
    gl.deleteVertexArray(b.vao)
    gl.deleteBuffer(b.v)
    if(b.f)gl.deleteBuffer(b.f)
    if(b.rig)gl.deleteBuffer(b.rig)
  }
  function makeMesh(buf,at,hair){
    const [count,len]=new Uint32Array(buf,at,2)
    at+=8
    const data=new Float32Array(buf,at,9*count)
    at+=36*count
    const indices=new Uint32Array(buf,at,len)
    at+=len*4
    const stride=left&&!isPH()?8:9
    const mesh={vao:gl.createVertexArray(),v:gl.createBuffer(),len,end:at,stride}
    try{
      gl.bindVertexArray(mesh.vao)
      gl.bindBuffer(gl.ARRAY_BUFFER,mesh.v)
      if(left){
        mesh.section28=createSection28(data,indices)
        // Draw source as triangle soup for exact integer face IDs, without an
        // expanded CPU copy of the full GLB. Smaller right meshes stay indexed.
        check(len%3===0&&len/3<=0xffffff,'源网格三角面数量超出拾取范围')
        gl.bufferData(gl.ARRAY_BUFFER,4*stride*len,gl.STATIC_DRAW)
        graphError()
        const chunk=new Float32Array(Math.min(49152,len)*stride)
        for(let start=0;start<len;start+=49152){
          const n=Math.min(49152,len-start)
          for(let i=0;i<n;i++){
            const v=indices[start+i]*9
            for(let k=0;k<stride;k++)chunk[stride*i+k]=data[v+k]
          }
          gl.bufferSubData(gl.ARRAY_BUFFER,4*stride*start,chunk,0,n*stride)
        }
      }else{
        gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW)
        mesh.f=gl.createBuffer()
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.f)
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW)
      }
      for(const [i,k,offset] of [[0,3,0],[1,3,12],[2,2,24],[3,1,32]]){
        if(stride===8&&i===3)continue
        gl.vertexAttribPointer(i,k,gl.FLOAT,false,stride*4,offset)
        gl.enableVertexAttribArray(i)
      }
      if(hair){
        check(boneData&&boneData.length===8*count,'动态权重数量不匹配，请重新计算。')
        mesh.rig=gl.createBuffer()
        gl.bindBuffer(gl.ARRAY_BUFFER,mesh.rig)
        gl.bufferData(gl.ARRAY_BUFFER,boneData,gl.STATIC_DRAW)
        for(const i of [4,5]){
          gl.vertexAttribPointer(i,4,gl.FLOAT,false,32,(i-4)*16)
          gl.enableVertexAttribArray(i)
        }
        mesh.pivots=centers(data,boneData,count)
      }
      // A large source may include shoulders or a torso. Bound the orthographic
      // range by its actual geometry, not by the size of a reference head.
      let extent=0
      for(let j=0;j<data.length;j+=9)extent=Math.max(extent,Math.abs(data[j]),Math.abs(data[j+1]),Math.abs(data[j+2]))
      mesh.extent=extent
      // Do not keep the large upload buffer alive just for framing. Ignore
      // shoulders and any torso below the source cut, but include the original
      // strands (before rig offsets) all the way down to their tips.
      const box=emptyBox()
      let floor=Infinity
      if(left)for(const p of meta?.curve||[])floor=Math.min(floor,p[1])
      if(!Number.isFinite(floor))floor=-Infinity
      for(let i=0;i<indices.length;i++){
        const j=indices[i]*9
        if(!left||data[j+1]>=floor||faceMask?.[Math.floor(i/3)])
          include(box,data[j],data[j+1],data[j+2])
      }
      mesh.bounds=box
      gl.bindVertexArray(null)
      graphError()
      return mesh
    }catch(err){dispose(mesh);throw err}
  }
  // Approximate each weighted cluster's pivot using its upper attachment zone.
  // Bind poses and actual collisions remain under game control.
  function centers(data,rig,count){
    const pivots=Array.from({length:16},()=>({x:0,y:0,z:0,w:0,lo:Infinity,hi:-Infinity}))
    for(let pass=0;pass<2;pass++){
      for(let i=0;i<count;i++){
        const y=data[9*i+1]
        for(let k=0;k<4;k++){
          const wt=rig[8*i+k],j=rig[8*i+4+k]
          if(wt<.025||j===15)continue
          const v=pivots[j]
          if(!pass){v.lo=Math.min(v.lo,y);v.hi=Math.max(v.hi,y)}
          else if(y>=v.hi-.14*(v.hi-v.lo)){
            v.x+=wt*data[9*i];v.y+=wt*y;v.z+=wt*data[9*i+2];v.w+=wt
          }
        }
      }
    }
    return pivots.map(p=>p.w?[p.x/p.w,p.y/p.w,p.z/p.w]:[0,0,0])
  }
  function animation(pivots,t){
    const matrices=new Float32Array(16*16)
    for(let i=15;i>=0;i--){
      const tip=i%3===1, parent=tip?i+1:-1, id=16*i
      const [x,y,z]=pivots[i]
      // Secondary joints lag the parent. Rotate around the local attachment,
      // compose the two joints and blend with the original four weights on GPU.
      const phase=t*3.05-(tip?.54:0)-Math.floor(i/3)*.072
      const a=i===15?0:(tip?.132:.176)*Math.sin(phase)
      const b=i===15?0:.065*Math.sin(.8*phase-.7)
      const c=Math.cos(a),s=Math.sin(a),f=Math.cos(b),r=Math.sin(b)
      const local=[c,s,0,0,-s*f,c*f,r,0,s*r,-c*r,f,0,
        x-c*x+s*(f*y-r*z),y-s*x-c*(f*y-r*z),z-r*y-f*z,1]
      if(parent<0)matrices.set(local,id)
      else for(let j=0;j<4;j++)for(let h=0;h<4;h++)
        for(let k=0;k<4;k++)matrices[id+4*j+h]+=matrices[parent*16+4*k+h]*local[4*j+k]
    }
    gl.uniformMatrix4fv(uni('joint[0]'),false,matrices)
  }
  async function texture(url){
    const img=new Image()
    img.src=url
    try{await img.decode()}catch(e){throw Error('预览贴图读取失败，请重新计算。')}
    const limit=Math.min(4096,gl.getParameter(gl.MAX_TEXTURE_SIZE))
    const ratio=Math.min(1,limit/Math.max(img.width,img.height))
    let bitmap=null
    const tex=gl.createTexture()
    try{
      // Normal AG and opacity are independent channels, not premultiplied RGB.
      if(ratio<1)bitmap=await createImageBitmap(img,{resizeWidth:Math.max(1,Math.round(img.width*ratio)),resizeHeight:Math.max(1,Math.round(img.height*ratio)),resizeQuality:'high',premultiplyAlpha:'none',colorSpaceConversion:'none'})
      bind(0,tex)
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE)
      for(const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE)
      // PH skin alpha encodes a shader parameter. Only the hair uses actual opacity.
      const format=url.startsWith('/ph/')&&!url.endsWith('/source')?gl.RGB:gl.RGBA
      gl.texImage2D(gl.TEXTURE_2D,0,format,format,gl.UNSIGNED_BYTE,bitmap||img)
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR)
      gl.generateMipmap(gl.TEXTURE_2D)
      graphError()
      return tex
    }catch(e){gl.deleteTexture(tex);throw e}
    finally{bitmap?.close()}
  }
  function release(a){for(const t of a)if(t)gl.deleteTexture(t)}
  async function materials(occUrl,normalUrl,bodyOccUrl){
    if(left||!meshes.length)return
    const key=revision,fresh=[]
    try{
      for(const url of [occUrl,normalUrl,bodyOccUrl]){
        fresh.push(await texture(url))
        if(key!==revision){release(fresh);return}
      }
      release(maps);maps=fresh
      render()
    }catch(e){
      release(fresh)
      if(key===revision){release(maps);maps=[];throw e}
    }
  }
  let restMesh=null
  function showPose(bytes){
    if(restMesh){dispose(meshes[0]);meshes[0]=restMesh;restMesh=null}
    if(bytes){
      const pose=makeMesh(bytes,0,false)
      restMesh=meshes[0];meshes[0]=pose
    }
    render()
  }
  async function upload(buf,at,n,initial){
    if(restMesh){dispose(restMesh);restMesh=null}
    const id=++revision, key=model
    const parts=[],fresh=[],next=initial||key!==owner?[]:textures.slice()
    release(maps);maps=[]
    try{
      for(let i=0;i<n;i++){
        const part=makeMesh(buf,at,!left&&i===2)
        parts.push(part);at=part.end
      }
      for(let i=0;i<n;i++){
        if(!next[i]||!left&&(i<2||isPH())){
          const prefix=!left&&isPH()?'/ph/':'/'
          next[i]=await texture(prefix+key+'/'+(left?'source':['face','body','source'][i]))
          fresh.push(next[i])
          check(id===revision&&model===key,'预览已改变，请重算。')
        }
      }
    }catch(e){parts.forEach(dispose);release(fresh);throw e}
    next.length=n
    meshes.forEach(dispose);meshes=parts
    for(let i=0;i<textures.length;i++)if(textures[i]&&next[i]!==textures[i])gl.deleteTexture(textures[i])
    textures=next;owner=key
    layers()
    return at
  }
  function uploadMask(){
    bind(1,palette)
    gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,2048,labels.length/2048,0,gl.RED,gl.UNSIGNED_BYTE,labels)
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST)
  }
  function layers(){
    if(left&&meshes.length){
      const count=meshes[0].len/3
      if(!palette)palette=gl.createTexture()
      labels=new Uint8Array(2048*Math.ceil(count/2048))
      if(faceMask&&faceMask.length===count)
        for(let i=0;i<count;i++)labels[i]=faceMask[i]?1:0
      uploadMask()
    }
    scene++
    cursor=null
    render()
  }
  function clear(){
    if(restMesh){dispose(restMesh);restMesh=null}
    revision++
    meshes.forEach(dispose);meshes=[]
    release([...textures,...maps,palette])
    textures=[];maps=[];palette=null;labels=null;owner=null;cursor=null
    disposeProbe()
    scene++
    render()
  }
  function parameters(){
    gl.uniform4f(uni('pose'),Math.cos(yaw),Math.sin(yaw),Math.cos(pitch),Math.sin(pitch))
    gl.uniform2f(uni('zoom'),S*2/W,S*2/H)
    gl.uniform3fv(uni('center'),center)
    gl.uniform1f(uni('clipScale'),clipScale)
    gl.uniform3fv(uni('lamp'),[[-.43,.54,.84],[-.94,.1,.33],[.94,.1,.33],[0,.93,.25],[0,0,0]][+$('light').value])
    gl.uniform1i(uni('white'),$('white').checked)
    gl.uniform1i(uni('band'),!left&&$('band').checked)
    gl.uniform1i(uni('diagnostic'),diagnosing())
    gl.uniform1i(uni('weight'),!left&&$('weight').checked)
    gl.uniform1i(uni('material'),!left&&maps.length===3&&$('material').checked)
    gl.uniform1i(uni('splitColor'),hairView()==='color'||painting())
    const showZones=left&&seedPicking||hairView()==='zones'&&!painting()
    gl.uniform1i(uni('zones'),showZones)
    if(showZones){
      gl.uniform1i(uni('trimEnds'),kind==='hair'&&trimHair)
      // PH supplies exact signed distances in the ninth component. During
      // a drag only apply the changes relative to that uploaded surface.
      const relative=isPH()&&baseOpt
      const knots=a=>a.flatMap((h,i)=>[h,a[(i+1)%12],tangent(a,i),tangent(a,i+1)])
      const baseline=relative&&knots(baseOpt.levels)
      gl.uniform1i(uni('signedCut'),!!relative)
      gl.uniform1f(uni('cutSlope'),slope-(relative?baseOpt.slope:0))
      gl.uniform4fv(uni('cutKnots[0]'),knots(levels).map((v,i)=>baseline?v-baseline[i]:v))
    }
    gl.uniform1i(uni('swinging'),swing())
    if(swing())animation(meshes[2].pivots,performance.now()/1000)
    bind(1,palette||textures[0])
    bind(3,maps[1]||textures[0])
  }
  function batch(probe,paintProbe=false){
    gl.uniform1i(uni('probe'),probe)
    const style=hairView()
    gl.uniform1i(uni('ghost'),0)
    gl.uniform1i(uni('isolated'),style==='hide'||style==='ghost'&&!paintProbe?1:0)
    for(let i=0;i<meshes.length;i++){
      if(i===2&&!$('hair').checked)continue
      const part=meshes[i]
      gl.bindVertexArray(part.vao)
      bind(0,textures[i])
      // Body UVs use the native body map. The head atlas already contains
      // the transferred body samples along its own rim, in a different chart.
      bind(2,maps[i===1?2:0]||textures[i])
      gl.uniform1i(uni('kind'),left?0:i+1)
      if(left)gl.drawArrays(gl.TRIANGLES,0,part.len)
      else gl.drawElements(gl.TRIANGLES,part.len,gl.UNSIGNED_INT,0)
    }
    if(style==='ghost'&&!probe&&meshes.length){
      // Write the nearest strand's depth before blending, to keep many
      // overlapping transparent layers from hiding the skin again.
      gl.uniform1i(uni('isolated'),2)
      gl.colorMask(false,false,false,false)
      gl.drawArrays(gl.TRIANGLES,0,meshes[0].len)
      gl.colorMask(true,true,true,true)
      gl.enable(gl.BLEND)
      gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
      gl.depthFunc(gl.EQUAL)
      gl.uniform1i(uni('ghost'),1)
      gl.drawArrays(gl.TRIANGLES,0,meshes[0].len)
      gl.disable(gl.BLEND)
      gl.depthFunc(gl.LESS)
    }
    gl.bindVertexArray(null)
  }
  // Separate single-sample picking buffer. 24 bits each for depth and
  // face ID. A brush stroke reads once; it never paints through the mesh.
  function disposeProbe(){
    if(!shot)return
    gl.deleteRenderbuffer(shot.z)
    for(const t of shot.buffers)gl.deleteRenderbuffer(t)
    gl.deleteFramebuffer(shot.fb)
    shot=null;lastProbe=''
  }
  function makeProbe(w,h){
    disposeProbe()
    const fb=gl.createFramebuffer(),z=gl.createRenderbuffer(),buffers=[]
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb)
    function attach(target,fmt,r){
      gl.bindRenderbuffer(gl.RENDERBUFFER,r)
      gl.renderbufferStorage(gl.RENDERBUFFER,fmt,w,h)
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER,target,gl.RENDERBUFFER,r)
    }
    attach(gl.DEPTH_ATTACHMENT,gl.DEPTH_COMPONENT24,z)
    for(let i=0;i<(left?2:1);i++){
      buffers.push(gl.createRenderbuffer())
      attach(gl.COLOR_ATTACHMENT0+i,gl.RGBA8,buffers[i])
    }
    gl.drawBuffers(left?[gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]:[gl.COLOR_ATTACHMENT0])
    const complete=gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE
    gl.bindFramebuffer(gl.FRAMEBUFFER,null)
    shot={fb,z,buffers,w,h,depth:new Uint8Array(w*h*4)}
    if(!complete){disposeProbe();throw Error('显卡无法创建可见面检测缓冲区，请缩小预览。')}
  }
  function inspect(pick=false){
    const ratio=Math.min(canvas.width/W,1450/Math.max(W,H))
    const w=Math.max(1,Math.round(W*ratio)),h=Math.max(1,Math.round(H*ratio))
    const key=[W,H,yaw,pitch,...center,scale,scene,hairView(),$('hair').checked].join('/')
    if(shot?.w!==w||shot?.h!==h)makeProbe(w,h)
    const ghostPick=pick&&hairView()==='ghost'
    if(!pick&&lastProbe===key&&!swing())return
    gl.bindFramebuffer(gl.FRAMEBUFFER,shot.fb)
    gl.viewport(0,0,w,h)
    gl.disable(gl.DITHER)
    try{
      if(ghostPick||lastProbe!==key||swing()){
        gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
        batch(true,ghostPick)
        if(!ghostPick){
          gl.readBuffer(gl.COLOR_ATTACHMENT0)
          gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,shot.depth)
          lastProbe=key
        }else lastProbe=''
      }
      if(pick){
        const ids=new Uint8Array(w*h*4)
        gl.readBuffer(gl.COLOR_ATTACHMENT1)
        gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,ids)
        return ids
      }
    }finally{
      gl.bindFramebuffer(gl.FRAMEBUFFER,null)
      gl.enable(gl.DITHER)
      gl.viewport(0,0,canvas.width,canvas.height)
    }
  }
  const unpack=(a,i)=>a[i]|(a[i+1]<<8)|(a[i+2]<<16)
  function project([x,y,z]){
    x-=center[0];y-=center[1];z-=center[2]
    const X=x*Math.cos(yaw)+z*Math.sin(yaw),Z=-x*Math.sin(yaw)+z*Math.cos(yaw)
    return [W/2+S*X,H/2-S*(y*Math.cos(pitch)-Z*Math.sin(pitch)),Z*Math.cos(pitch)+y*Math.sin(pitch)]
  }
  function visible([x,y,z]){
    if(!shot||x<0||x>=W||y<0||y>=H)return false
    const i=4*(Math.floor(x*shot.w/W)+shot.w*(shot.h-1-Math.floor(y*shot.h/H)))
    if(!shot.depth[i+3])return !!meta.error
    const surface=(1-2*unpack(shot.depth,i)/16777215)/clipScale
    return z>=surface-Math.max(.004,1.5/S)
  }
  function trace(arr,c,width,closed=true){
    ctx.lineWidth=width;ctx.strokeStyle=c
    const a=arr.map(project)
    let distance=0
    for(let i=0;i<a.length-(closed?0:1);i++){
      const [x,y,z]=a[i],q=a[(i+1)%a.length],dx=q[0]-x,dy=q[1]-y,dz=q[2]-z
      const length=Math.hypot(dx,dy)
      if(!length)continue
      const steps=Math.min(300,Math.ceil(length/3))
      for(let j=0;j<steps;j++){
        const t=(j+.5)/steps
        const on=visible([x+t*dx,y+t*dy,z+t*dz])
        if(on&&left)paths.push({x:x+t*dx,y:y+t*dy})
        if(!on&&(distance+length*t)%12>6)continue
        ctx.globalAlpha=on?1:.56
        ctx.beginPath()
        ctx.moveTo(x+dx*j/steps,y+dy*j/steps)
        ctx.lineTo(x+dx*(j+1)/steps,y+dy*(j+1)/steps)
        ctx.stroke()
      }
      distance+=length
    }
    ctx.globalAlpha=1
  }
  // Match the server's periodic PCHIP height field during drags. Once
  // released, use the exact server-computed intersections and UV seam.
  function tangent(a,j){
    const r=a[j%12]-a[(j+11)%12],s=a[(j+1)%12]-a[j%12]
    return r*s<=0?0:2*r*s/(r+s)
  }
  function height(a,t){
    const i=Math.floor(t),d=t-i
    return a[i]*(1+2*d)*(1-d)**2+a[(i+1)%12]*(3-2*d)*d*d+
      tangent(a,i)*d*(1-d)**2-tangent(a,i+1)*d*d*(1-d)
  }
  let lastCtrl=[]
  function section28(){
    const active=levels.some((v,i)=>v!==baseOpt?.levels[i])||slope!==baseOpt?.slope||pendingBrush
    if(active)return meshes[0].section28(levels,slope,faceMask,skinSeed,meta.rim,height)
    const n=meta.realCount
    return {curve:meta.curve,ctrl:meta.ctrl,edges:meta.curve.map((_,i)=>i+1<n||n===meta.curve.length)}
  }
  function skinAnchor(){
    // Read only the selected source triangle. The cached GPU mesh also
    // covers undo/redo and plans restored without a new source upload.
    const mesh=meshes[0]
    if(skinSeed===null||skinSeed>=mesh.len/3)return
    if(mesh.anchorId!==skinSeed){
      const stride=mesh.stride,tri=new Float32Array(3*stride)
      gl.bindBuffer(gl.ARRAY_BUFFER,mesh.v)
      gl.getBufferSubData(gl.ARRAY_BUFFER,skinSeed*3*stride*4,tri)
      mesh.anchorId=skinSeed
      mesh.anchor=[0,1,2].map(i=>(tri[i]+tri[stride+i]+tri[2*stride+i])/3)
    }
    const p=project(mesh.anchor),[x,y]=p
    ctx.save()
    if(!visible(p)){ctx.setLineDash([3,2]);ctx.globalAlpha=.65}
    ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2)
    ctx.strokeStyle='#102333';ctx.lineWidth=5;ctx.stroke()
    ctx.strokeStyle='#f6e77b';ctx.lineWidth=2.5;ctx.stroke()
    ctx.fillStyle='#fff6bf';ctx.beginPath();ctx.arc(x,y,2.5,0,Math.PI*2);ctx.fill()
    ctx.restore()
  }
  function diagnosticOverlay(){
    trace(meta.rim,'#5ab1ff',2.6)
    for(const edge of meta.diagnostics.edges||[])trace(edge,'#52ffd1',2.5,false)
    const prior=diagnosticView==='before'
    ctx.save()
    for(const pos of diagnosticPoints()){
      const p=project(pos),[x,y]=p
      if(x<-8||x>W+8||y<-8||y>H+8)continue
      const on=visible(p)
      ctx.globalAlpha=on?1:.8
      ctx.beginPath();ctx.arc(x,y,prior?5:4,0,Math.PI*2)
      if(on&&!prior){ctx.fillStyle='#ff293e';ctx.fill()}
      ctx.strokeStyle='#3b1020';ctx.lineWidth=3.6;ctx.stroke()
      ctx.strokeStyle='#ff5661';ctx.lineWidth=2;ctx.stroke()
    }
    ctx.restore()
  }
  function overlay(){
    ctx.clearRect(0,0,W,H)
    points=[];paths=[]
    if(!meta||!meshes.length)return
    if(painting()){
      if(cursor){
        const tint=brushMode==='hair'?'#54ffcd':brushMode==='skin'?'#ffa461':'#bbbfff'
        ctx.beginPath();ctx.arc(cursor.x,cursor.y,+$('brushSize').value,0,Math.PI*2)
        ctx.fillStyle=tint+'22';ctx.fill()
        ctx.lineWidth=3;ctx.strokeStyle='#102333';ctx.stroke()
        ctx.lineWidth=1.6;ctx.strokeStyle=tint;ctx.stroke()
      }
      return
    }
    if(!left){
      if(diagnosing())diagnosticOverlay()
      else if($('lines').checked&&!meta.error){
        trace(meta.rim,'#ffd477',2)
        trace(meta.seam,'#52ffd1',2)
      }
      return
    }
    const {curve,ctrl,edges}=section28()
    lastCtrl=ctrl
    let start=0
    for(let i=1;i<=curve.length;i++){
      if(i<curve.length&&edges[i]===edges[start])continue
      const line=curve.slice(start,i)
      line.push(curve[i%curve.length])
      trace(line,edges[start]?'#52ffd1':'#ffc575',2.6,false)
      start=i
    }
    skinAnchor()
    if(seedPicking)return
    ctrl.forEach((p,i)=>{
      const v=project(p),[x,y]=v
      if(!visible(v)&&drag?.i!==i){
        if($('pointBox')?.open&&+$('pointIndex').value===i){
          ctx.save();ctx.strokeStyle='#ffca69';ctx.lineWidth=2;ctx.setLineDash([3,2])
          ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.stroke();ctx.restore()
        }
        return
      }
      points.push({x,y,i})
      const at=curve.findIndex(q=>p===q||p.every((x,k)=>x===q[k]))
      ctx.fillStyle=edges[at]?'#73ffda':'#ffc575';ctx.strokeStyle='#102333';ctx.lineWidth=2
      ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fill();ctx.stroke()
      if($('pointBox')?.open&&+$('pointIndex').value===i){
        ctx.strokeStyle='#ffca69';ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.stroke()
      }
    })
  }
  function render(){
    if(anim){cancelAnimationFrame(anim);anim=0}
    if(!ink.clientWidth||!ink.clientHeight||gl.isContextLost())return
    W=ink.clientWidth;H=ink.clientHeight;S=scale*Math.min(H,W)
    const d=Math.min(devicePixelRatio,2)
    for(const c of [canvas,ink]){
      if(c.width!==Math.round(W*d))c.width=Math.round(W*d)
      if(c.height!==Math.round(H*d))c.height=Math.round(H*d)
    }
    ctx.setTransform(d,0,0,d,0,0)
    gl.viewport(0,0,canvas.width,canvas.height)
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
    if(meshes.length){
      clipScale=1/Math.max(5,Math.max(...meshes.map(m=>m.extent))*2+Math.hypot(...center)+1)
      parameters()
      batch(false)
      if(meta&&(left&&!painting()||!left&&$('lines').checked&&!meta.error||diagnosing()))inspect()
    }
    overlay()
    if(swing()){
      frameStarted=performance.now()
      const tick=now=>{
        if(now-frameStarted<31){anim=requestAnimationFrame(tick);return}
        render()
      }
      anim=requestAnimationFrame(tick)
    }
  }
  new ResizeObserver(redraw).observe(ink)

  function camera(){return {yaw,pitch,center:[...center],scale}}
  function syncFrom(other){
    ;({yaw,pitch,scale,center}=other.camera())
    redraw()
  }
  function changed(){
    if($('sync').checked)(left?right:source).syncFrom(api)
    redraw()
  }
  function emptyBox(){return [Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity]}
  function include(b,x,y,z){
    b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.min(b[2],z)
    b[3]=Math.max(b[3],x);b[4]=Math.max(b[4],y);b[5]=Math.max(b[5],z)
  }
  function includeHead(b){
    // Miwa bust is cropped below the shoulder. Include the shoulder silhouette
    // on both synced views so a small imported head cannot fill the frame.
    if(!left&&meshes[1]){
      const a=meshes[1].bounds
      const head=meshes[0]?.bounds
      if(isPH()&&head&&a&&Number.isFinite(a[0])&&head[4]>head[1]){
        // The calibration mesh may include extended arms or a full torso.
        // Frame only the shoulders and upper chest relative to this head.
        const h=head[4]-head[1],x=(head[0]+head[3])/2,z=(head[2]+head[5])/2
        include(b,Math.max(a[0],x-1.25*h),Math.max(a[1],head[1]-.78*h),Math.max(a[2],z-h))
        include(b,Math.min(a[3],x+1.25*h),a[4],Math.min(a[5],z+h))
      }else if(a&&Number.isFinite(a[0])){include(b,a[0],a[1],a[2]);include(b,a[3],a[4],a[5])}
    }
    for(const m of [meshes[0],meshes[2]]){
      const a=m?.bounds
      if(!a||!Number.isFinite(a[0]))continue
      include(b,a[0],a[1],a[2]);include(b,a[3],a[4],a[5])
    }
  }
  function frame(close){
    center=close?[0,-.18,.05]:[0,.25,0]
    scale=close?.83:.34
    if(close&&isPH()&&meta){
      const box=emptyBox()
      for(const edge of [meta.rim,meta.seam])for(const p of edge||[])include(box,...p)
      const span=Math.max(box[3]-box[0],box[4]-box[1],box[5]-box[2])
      if(Number.isFinite(span)&&span>0){
        center=[0,1,2].map(i=>(box[i]+box[i+3])*.5)
        scale=clamp(.58/span,.001,3)
      }
    }
    if(!close&&meta){
      const b=emptyBox()
      includeHead(b)
      if($('sync').checked)(left?right:source).includeHead(b)
      const lip=emptyBox()
      for(const curve of [meta.rim,meta.seam,meta.curve])
        for(const p of curve||[])include(lip,p[0],p[1],p[2])
      if(Number.isFinite(lip[0])){
        // Leave some neck below the seam, measured in neck widths.
        const depth=.39*Math.max(lip[3]-lip[0],lip[5]-lip[2])
        include(b,lip[0],lip[1]-depth,lip[2])
        include(b,lip[3],lip[4],lip[5])
      }
      if(Number.isFinite(b[0])){
        center=[0,1,2].map(i=>(b[i]+b[i+3])*.5)
        const x=b[3]-b[0],y=b[4]-b[1],z=b[5]-b[2]
        const a=Math.abs(Math.cos(yaw)),s=Math.abs(Math.sin(yaw))
        const w=a*x+s*z,h=Math.abs(Math.cos(pitch))*y+Math.abs(Math.sin(pitch))*(a*z+s*x)
        const aspect=ink.clientWidth/Math.max(1,ink.clientHeight)||1
        scale=clamp(.88/Math.max(w/Math.max(1,aspect),h/Math.max(1,1/aspect),.001),.001,3)
      }
    }
    redraw()
  }
  function turn(y,p){yaw=y;pitch=clamp(p,-1.45,1.45);redraw()}
  function focusProblem(markers,index){
    if(left||!markers.length||!meta.rim?.length)return
    const average=arr=>[0,1,2].map(k=>arr.reduce((s,p)=>s+p[k],0)/arr.length)
    const origin=average(meta.rim)
    const radius=Math.max(1e-5,...meta.rim.map(p=>Math.hypot(p[0]-origin[0],p[2]-origin[2])))
    // Cluster nearby contacts by neck radius. Repeated clicks cycle between
    // patches rather than walking a potentially long list of adjacent faces.
    const groups=[]
    for(const p of markers){
      const near=groups.find(([q])=>Math.hypot(q[0]-p[0],q[1]-p[1],q[2]-p[2])<radius*.46)
      if(near)near.push(p)
      else groups.push([p])
    }
    groups.sort((a,b)=>b.length-a.length)
    center=average(groups[index%groups.length])
    yaw=-Math.atan2(center[0]-origin[0],center[2]-origin[2])
    pitch=0
    scale=clamp(.65/radius,.03,3)
    changed()
  }
  function pickSource(x,y){
    parameters()
    const pixels=inspect(true),{w,h}=shot
    const j=Math.floor(y*h/H),i=Math.floor(x*w/W)
    if(i<0||i>=w||j<0||j>=h)return
    applySeed(unpack(pixels,((h-j-1)*w+i)*4)-1)
  }
  function stamp(d,x,y){
    const r=+$('brushSize').value,w=shot.w,h=shot.h,sx=w/W,sy=h/H
    const k=d.mode==='hair'?2:d.mode==='skin'?4:6
    const x0=Math.max(0,Math.floor((x-r)*sx)),x1=Math.min(w,Math.ceil((x+r)*sx))
    const y0=Math.max(0,Math.floor((y-r)*sy)),y1=Math.min(h,Math.ceil((y+r)*sy))
    for(let j=y0;j<y1;j++)for(let i=x0;i<x1;i++){
      if(((i+.5)/sx-x)**2+((j+.5)/sy-y)**2>r*r)continue
      const id=unpack(d.pixels,((h-1-j)*w+i)*4)-1
      if(id>=0&&id<meshes[0].len/3&&!d.ids.has(id)){
        d.ids.add(id)
        labels[id]=(labels[id]&1)|k
      }
    }
  }
  function paint(d,x,y){
    const dx=x-d.x,dy=y-d.y
    const n=Math.max(1,Math.ceil(Math.hypot(dx,dy)/Math.max(2,+$('brushSize').value*.45)))
    const count=d.ids.size
    for(let i=1;i<=n;i++)stamp(d,d.x+dx*i/n,d.y+dy*i/n)
    if(count!==d.ids.size){
      uploadMask()
      redraw()
    }
    d.x=x;d.y=y
    cursor={x,y}
    overlay()
  }
  ink.oncontextmenu=e=>e.preventDefault()
  ink.onwheel=e=>{
    e.preventDefault()
    if(drag)return
    scale=clamp(scale*Math.exp(-e.deltaY*.001),.03,3)
    changed()
  }
  ink.onpointerdown=e=>{
    if(!meta||!meshes.length||drag||loading||busy)return
    const x=e.offsetX,y=e.offsetY
    if(left&&painting()&&e.button===0&&!e.altKey){
      parameters()
      const pixels=inspect(true)
      ink.setPointerCapture(e.pointerId)
      drag={ink,x,y,mode:brushMode,pixels,ids:new Set(),pointer:e.pointerId}
      paint(drag,x,y)
      return
    }
    const pt=points.slice().sort((a,b)=>Math.hypot(x-a.x,y-a.y)-Math.hypot(x-b.x,y-b.y)).find(a=>Math.hypot(x-a.x,y-a.y)<12)
    const hit=left&&paths.some(a=>Math.hypot(x-a.x,y-a.y)<8)
    const seed=left&&seedPicking&&e.button===0
    const edit=!!(left&&!seed&&e.button===0&&!painting()&&(pt||hit||picking||e.shiftKey))
    ink.setPointerCapture(e.pointerId)
    drag={ink,x,y,yaw,pitch,center:[...center],pan:e.button===2,seed,edit,i:pt?.i,levels:[...levels],pointer:e.pointerId}
    if(edit&&pt&&$('pointIndex')){
      $('pointIndex').value=String(pt.i)
      if($('pointHeight'))displayPoint()
    }
    if(edit&&(picking||e.shiftKey)){
      const anchors=paths.length?paths:lastCtrl.map(project).map(([x,y])=>({x,y}))
      const a=anchors.sort((a,b)=>Math.abs(a.x-x)-Math.abs(b.x-x))[0]
      if(!a){drag=null;return}
      drag.y=a.y;drag.i=undefined;picking=false;$('pick').classList.remove('active')
      ink.onpointermove(e)
    }
  }
  ink.onpointermove=e=>{
    const d=drag
    if(!d){
      if(painting()){cursor={x:e.offsetX,y:e.offsetY};overlay()}
      return
    }
    if(d.ink!==ink||d.pointer!==e.pointerId)return
    if(d.ids){paint(d,e.offsetX,e.offsetY);return}
    const dx=e.offsetX-d.x,dy=e.offsetY-d.y
    if(d.seed){
      if(Math.hypot(dx,dy)<4)return
      d.seed=false
    }
    if(d.edit){
      if(!d.changed&&Math.abs(dy)<.25)return
      if(!d.changed){record();d.changed=true}
      levels=d.levels.map((v,i)=>clamp(v-(i===d.i||d.i===undefined?dy:0)/(S*Math.max(.25,Math.cos(pitch))),-1.6,1.4))
      dirty=true;display();overlay();refresh()
      if(hairView()==='zones')redraw()
    }else if(d.pan){
      const x=-dx/S,y=dy/S
      center=[d.center[0]+x*Math.cos(yaw)+y*Math.sin(yaw)*Math.sin(pitch),
              d.center[1]+y*Math.cos(pitch),d.center[2]+x*Math.sin(yaw)-y*Math.cos(yaw)*Math.sin(pitch)]
      changed()
    }else{
      document.querySelector('.views .selected')?.classList.remove('selected')
      yaw=d.yaw+dx*.009;pitch=clamp(d.pitch+dy*.009,-1.45,1.45)
      changed()
    }
  }
  ink.onpointerleave=()=>{cursor=null;if(painting())overlay()}
  function finish(cancel){
    const d=drag
    if(d?.ink!==ink)return
    drag=null
    if(d.ids){
      for(const id of d.ids)labels[id]&=1
      uploadMask()
      redraw()
      if(!cancel&&d.ids.size)commitPaint(Array.from(d.ids),d.mode)
    }else if(d.seed&&!cancel&&seedPicking)pickSource(d.x,d.y)
    else if(d.edit&&d.changed)update()
  }
  ink.onpointerup=e=>{if(e.pointerId===drag?.pointer)finish(false)}
  ink.onpointercancel=ink.onlostpointercapture=e=>{if(e.pointerId===drag?.pointer)finish(true)}
  window.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&drag?.ink===ink&&drag.ids){
      e.stopImmediatePropagation()
      e.preventDefault()
      finish(true)
    }
  })
  canvas.addEventListener('webglcontextlost',e=>{
    e.preventDefault()
    $('feedback').textContent='三维预览已失去显卡连接，请重新载入工作台并恢复方案。'
  })
  const api={inspect:showPose,clear,turn,frame,focusProblem,draw:render,upload,points:()=>points,section28:()=>left&&meshes.length?section28():null,gl,materials,layers,camera,syncFrom,includeHead}
  return api
}

// D5 points always refer to the complete image, independent of pan, zoom and DPR.
// The draft belongs to the modal. Only the explicit confirmation enters project history.
function featureEditor(commit){
 const box=$('d5Dialog'),canvas=$('d5Canvas'),ctx=canvas.getContext('2d')
 const groups=[['画面左眼',0,4],['画面右眼',4,8],['唇缝',8,11]]
 const buttons=[],names=[],colors=[]
 let image=null,points=[],selected=0,placing=false,pointer=null,past=[],next=[]
 let w=0,h=0,k=1,ox=0,oy=0,fit=1
 const px=([x,y])=>[ox+x*k*image.naturalWidth,oy+y*k*image.naturalHeight]
 // Keep manual positions inside the open interval used by landmarks.validate.
 const clamp=n=>Math.min(.998,Math.max(.002,n))
 const norm=(x,y)=>[clamp((x-ox)/k/image.naturalWidth),clamp((y-oy)/k/image.naturalHeight)]
 const snapshot=()=>({points:copyMarks(points),selected})
 function remember(s){
  past.push(s)
  if(past.length>100)past.shift()
  next=[]
 }
 function restore(s){points=s.points;selected=s.selected;drawMarks()}
 function step(from,to){
  if(!from.length||pointer)return
  to.push(snapshot());restore(from.pop())
 }
 function drawMarks(){
  if(!box.open||!image||!w||!h)return
  ctx.clearRect(0,0,w,h)
  ctx.drawImage(image,ox,oy,k*image.naturalWidth,k*image.naturalHeight)
  const hidden=$('d5Hide').checked,ratio=k/fit
  $('d5Scale').textContent=Math.round(ratio*100)+'%'
  $('d5In').disabled=ratio>=11.999
  $('d5Out').disabled=ratio<=1.001
  $('d5Undo').disabled=!past.length||!!pointer
  $('d5Redo').disabled=!next.length||!!pointer
  $('d5Apply').disabled=!!pointer
  $('d5Place').setAttribute('aria-pressed',String(placing))
  canvas.classList.toggle('placing',placing)
  const [u,v]=points[selected]
  $('d5Active').textContent=names[selected]+'  ·  '+Math.round(u*image.naturalWidth)+', '+Math.round(v*image.naturalHeight)+' px'
  buttons.forEach((el,i)=>el.setAttribute('aria-pressed',String(i===selected)))
  if(hidden)return
  ctx.lineJoin='round';ctx.setLineDash([4,4])
  for(const [,start,end] of groups){
   ctx.beginPath()
   for(let i=start;i<end;i++)ctx.lineTo(...px(points[i]))
   if(end-start===4)ctx.closePath()
   ctx.lineWidth=3;ctx.strokeStyle='#06132688';ctx.stroke()
   ctx.lineWidth=1.3;ctx.strokeStyle=colors[start];ctx.stroke()
  }
  ctx.setLineDash([])
  function ring(x,y,r,c,width){
   ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI)
   ctx.lineWidth=width;ctx.strokeStyle=c;ctx.stroke()
  }
  const order=points.map((_,i)=>i).filter(i=>i!==selected)
  for(const i of [...order,selected]){
   const [x,y]=px(points[i])
   ring(x,y,5,'#061323',5);ring(x,y,5,colors[i],2.8)
   if(i===selected){ring(x,y,11,'#0b192a',3.5);ring(x,y,11,'#fff',1.6)}
  }
 }
 function center(x,y,zoom){
  k=Math.max(fit,Math.min(12*fit,zoom))
  ox=w/2-x*k*image.naturalWidth;oy=h/2-y*k*image.naturalHeight-12
  drawMarks()
 }
 function focus(set){
  const xs=set.map(p=>p[0]),ys=set.map(p=>p[1])
  const a=Math.min(...xs),b=Math.max(...xs),c=Math.min(...ys),d=Math.max(...ys)
  center((a+b)/2,(c+d)/2,Math.min(8*fit,w*.73/Math.max(1,(b-a)*image.naturalWidth),h*.61/Math.max(1,(d-c)*image.naturalHeight)))
 }
 function resize(){
  if(!box.open||!image)return
  const ratio=Math.min(2,devicePixelRatio)
  const old=w&&h?[...norm(w/2,h/2-12),k/fit]:null
  w=canvas.clientWidth;h=canvas.clientHeight
  if(!w||!h)return
  canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio)
  ctx.setTransform(ratio,0,0,ratio,0,0)
  fit=Math.min((w-12)/image.naturalWidth,(h-96)/image.naturalHeight)
  if(old)center(old[0],old[1],old[2]*fit)
  else focus(points)
 }
 new ResizeObserver(resize).observe(canvas)
 function zoom(amount,x=w/2,y=h/2){
  if(!image||pointer)return
  const prev=k
  k=Math.max(fit,Math.min(12*fit,k*amount))
  ox=x-(x-ox)*k/prev;oy=y-(y-oy)*k/prev
  drawMarks()
 }
 for(const [label,start,end] of groups){
  const field=document.createElement('fieldset')
  $('d5Groups').append(field)
  const title=document.createElement('legend');title.textContent=label;field.append(title)
  for(let i=start;i<end;i++){
   const btn=document.createElement('button')
   btn.textContent=(start===8?['左','中','右']:['左','上','右','下'])[i-start]
   names.push(label+' · '+btn.textContent)
   btn.setAttribute('aria-label',names[i])
   btn.title='放大'+label+'，选中'+btn.textContent+'点'
   btn.onclick=()=>{
    if(!image||pointer)return
    selected=i;$('d5Hide').checked=false
    focus(points.slice(start,end));canvas.focus()
   }
   field.append(btn);buttons.push(btn)
   colors.push(getComputedStyle(field).getPropertyValue('--mark').trim())
  }
 }
 function pick(x,y){
  if(!image||$('d5Hide').checked)return -1
  let closest=-1,distance=17
  points.forEach((p,i)=>{
   const [u,v]=px(p),d=Math.hypot(x-u,y-v)
   if(d<distance||d===distance&&i===selected){closest=i;distance=d}
  })
  return closest
 }
 canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(-Math.sign(e.deltaY)*.16),e.offsetX,e.offsetY)}
 canvas.onpointerdown=e=>{
  if(!image||pointer||![0,1].includes(e.button))return
  const x=e.offsetX,y=e.offsetY
  const i=e.button===1?-1:placing?selected:pick(x,y)
  if(i!==-1)selected=i
  pointer={i,id:e.pointerId,x,y,ox,oy,old:snapshot()}
  canvas.focus();canvas.setPointerCapture(e.pointerId)
  if(i!==-1&&placing){points[i]=norm(x,y);placing=false}
  if(i!==-1)pointer.start=px(points[i])
  canvas.classList.toggle('moving',i===-1)
  drawMarks()
 }
 canvas.onpointermove=e=>{
  const x=e.offsetX,y=e.offsetY
  if(!pointer){canvas.classList.toggle('hit',pick(x,y)!==-1);return}
  if(e.pointerId!==pointer.id)return
  const dx=x-pointer.x,dy=y-pointer.y
  if(pointer.i===-1){
   ox=Math.max(28-k*image.naturalWidth,Math.min(w-28,pointer.ox+dx))
   oy=Math.max(28-k*image.naturalHeight,Math.min(h-60,pointer.oy+dy))
  }else points[pointer.i]=norm(pointer.start[0]+dx,pointer.start[1]+dy)
  drawMarks()
 }
 function finish(e,cancel){
  if(pointer?.id!==e.pointerId)return
  const {i,old}=pointer;pointer=null
  canvas.classList.remove('moving')
  if(i>=0){
   if(cancel)points=old.points
   else if(points[i].some((v,j)=>v!==old.points[i][j]))remember(old)
  }
  drawMarks()
 }
 canvas.onpointerup=e=>finish(e,false)
 canvas.onpointercancel=canvas.onlostpointercapture=e=>finish(e,true)
 box.onkeydown=e=>{
  const key=e.key.toLowerCase()
  if((e.ctrlKey||e.metaKey)&&['z','y','s'].includes(key)){
   e.preventDefault()
   if(key!=='s')e.shiftKey||key==='y'?step(next,past):step(past,next)
  }
  const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key]
  if(!delta||pointer||!image||$('d5Hide').checked)return
  e.preventDefault();remember(snapshot())
  const [x,y]=points[selected],stepSize=e.shiftKey?5:1
  points[selected]=[clamp(x+stepSize*delta[0]/image.naturalWidth),clamp(y+stepSize*delta[1]/image.naturalHeight)]
  drawMarks()
 }
 $('d5In').onclick=()=>zoom(1.32)
 $('d5Out').onclick=()=>zoom(1/1.32)
 $('d5Fit').onclick=()=>center(.5,.5,fit)
 $('d5Focus').onclick=()=>focus(points)
 $('d5Hide').onchange=()=>{placing=false;drawMarks()}
 $('d5Place').onclick=()=>{placing=!placing;$('d5Hide').checked=false;drawMarks();canvas.focus()}
 $('d5Undo').onclick=()=>step(past,next)
 $('d5Redo').onclick=()=>step(next,past)
 $('d5Cancel').onclick=()=>box.close()
 $('d5Auto').onclick=()=>{box.close();commit([])}
 $('d5Apply').onclick=()=>{if(image&&!pointer){box.close();commit(points)}}
 box.onclose=()=>{if(!box.open){image=null;pointer=null;past=[];next=[];points=[];canvas.width=1;canvas.height=1}}
 return {async open(data){
  const pic=new Image()
  if(!/^data:image\/(jpeg|png);base64,/.test(data.image))return notify('定位图格式无效，请重新计算。',true)
  pic.src=data.image
  try{await pic.decode()}catch{return notify('无法读取定位图，请重新计算。',true)}
  if(data!==meta?.d5||busy||loading||dirty||box.open)return
  image=pic;points=copyMarks(data.points);w=h=0;selected=0;placing=false
  $('d5Hide').checked=false
  $('d5Tip').textContent=[meta.issue||meta.error,...(data.notes||[])].filter(Boolean).join(' ')
  canvas.classList.remove('hit','moving')
  box.showModal();resize();canvas.focus()
 }}
}

