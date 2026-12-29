'use strict'
const $=id=>document.getElementById(id), feedback=$('feedback')
const check=(ok,message)=>{if(!ok)throw Error(message)}
let ready=false,busy=false,loading=false,dirty=true,model=null,meta=null,info=null
let levels=Array(12).fill(-.27),slope=.34,angles=[0,0,0],offset=[0,.07,0],factor=1,shift=null,neckTrim=0,baseOpt=null
let drive='',kind='hair',strength=1,rootHold=.5,parts={},paint={hair:[],skin:[]}
let trimHair=false,landmarks=[]
let skinSeed=null,seedPicking=false
let diagnosticView='',diagnosticHair=null,issueIndex=0
const isD5=()=>drive==='generic'
const copyMarks=points=>points.map(p=>[...p])
const validMarks=points=>Array.isArray(points)&&points.length===11&&points.every(p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&v>=0&&v<=1))
const compatibleDrive=value=>value==='generic'?'generic':''
let picking=false,drag=null,brushMode='off',faceMask=null,boneData=null,baseMask=null,sourcePose=''
let historyCuts=[],future=[],savedCover='',coverName='',saveTimer,autoJob=Promise.resolve(),progressTimer,noticeTimer
let unsavedPlan=false,needsSave=false,saveGeneration=0
let message='',taskName='',started=0,lastLabel='',materialTicket='',pendingBrush=false
function notify(text,warning=false){
 clearTimeout(noticeTimer)
 feedback.classList.toggle('warn',warning)
 feedback.textContent=text
 if(text&&!warning)noticeTimer=setTimeout(()=>{if(feedback.textContent===text)feedback.textContent=''},7800)
}
feedback.onclick=()=>notify('')
async function post(path,body,headers={}){
 const r=await fetch('/'+path,{method:'POST',headers:{'X-FacePort':'18',...headers},body})
 if(r.status===413)throw Error('文件过大，请使用小于 160 MiB 的 GLB')
 if(!r.ok)throw Error(await r.text())
 return r
}
async function request(path,body){return (await post(path,body)).text()}
const json=async(path,o={})=>JSON.parse(await request(path,JSON.stringify(o)))
function encoded(file){return !file?'':new Promise((ok,no)=>{const r=new FileReader();r.onload=()=>ok(r.result.split(',')[1]);r.onerror=()=>no(Error('无法读取文件'));r.readAsDataURL(file)})}
function where(){
 const active=busy||loading
 const status=active?(lastLabel||taskName||'正在处理')+' · '+Math.floor((Date.now()-started)/1000)+' 秒':
  pendingBrush?'发束已更改 · 确认涂选后更新预览':!model?'请导入 GLB 或载入方案':dirty?'请更新预览':!meta?.ticket?'请先处理预览提示':!ready?'请核验游戏目录后生成':message||($('install').checked?'将同时复制到游戏目录，请退出游戏':'接合检查通过 · 仅保存到本地')
 $('where').textContent=$('where').title=status
 $('operation').className=active?'running':!$('make').disabled?'eligible':''
}
function progress(label){
 if(label){
  taskName=label;lastLabel='';started=Date.now()
  clearInterval(progressTimer)
  progressTimer=setInterval(async()=>{
   const stamp=started
   try{const s=await(await fetch('/progress')).text();if(started===stamp&&s)lastLabel=s}catch{}
   where()
  },850)
 }else{clearInterval(progressTimer);lastLabel=taskName=''}
 where()
}
function showDrive(wait,invalid){
 const generic=isD5(),selector=$('poseCheck'),d=generic&&!dirty&&meta?.d5
 showCapture(wait)
 $('drive').disabled=wait
 selector.disabled=invalid
 selector.hidden=!meta?.drive||!drive||!meta.ticket
 $('d5Quick').hidden=!generic||selector.hidden
 for(const btn of $('d5Quick').children){
  btn.disabled=invalid
  btn.setAttribute('aria-pressed',String(btn.dataset.pose===selector.value))
 }
 if(selector.dataset.drive!==drive){
  selector.dataset.drive=drive
  selector.replaceChildren(new Option('接合 · 源模眼',''))
  const poses={rest:'中性 · 模拟眼',blink:'闭眼',open:'张口',smile:'笑容',brow:'眉部',squint:'笑眼',wink:'单眼眨眼',a:'口型 A',i:'口型 I',u:'口型 U',e:'口型 E',o:'口型 O',gazeLeft:'视线 · 画面左',gazeRight:'视线 · 画面右',gazeUp:'视线 · 上',gazeDown:'视线 · 下'}
  for(const [value,label] of Object.entries(poses))selector.add(new Option(label,value))
 }
 $('driveNote').textContent=generic?'先核对眼口定位，再从动作菜单检查视线和闭眼。动作预览模拟虹膜，成品使用游戏眼材质和眼骨。':
   kind==='bald'?'保留源模的静态表情，搭配游戏发型。':trimHair?'仅保留裁线上方的头部和发束。':'保留裁线上方的头部和整束头发。'
 $('d5Panel').hidden=!generic
 if(!generic)return
 const available=d?.image&&validMarks(d.points)
 $('d5Edit').disabled=wait||!available
 $('d5Reset').hidden=!landmarks.length
 $('d5Reset').disabled=wait
 $('d5Status').textContent=loading?'定位中…':!model?'等待导入':!available?'暂无定位图':!meta.ticket?'请核对':d.manual?'已手动确认':'自动 · 待核对'
 $('d5Status').classList.toggle('warn',!!available&&!meta.ticket)
 $('d5Notes').textContent=d?.notes?.join(' ')||''
}
function showCapture(wait){
 const bald=kind==='bald'
 $('trimRow').hidden=bald
 $('trimHair').disabled=wait||bald
 $('trimHair').checked=!bald&&trimHair
 for(const el of $('sourceHair').options)el.hidden=el.disabled=bald&&!['solid','zones'].includes(el.value)
 $('hairKey').hidden=bald
 $('captureKey').hidden=!model||$('sourceHair').value!=='zones'||brushMode!=='off'
 $('fringeNote').textContent=trimHair?'发束下方将被裁掉，上部固定。可查看「骨骼权重」确认可动范围。':'自动补全鬓角和刘海。裁线上方固定，下方整段随动。可用笔刷修正。'
 $('captureStats').hidden=dirty||!$('captureStats').textContent
}
function captureSummary(m){
 const c=m?.capture
 if(c?.mode!=='force'||!['whole','hair','cut','discard'].every(k=>Number.isFinite(c[k])))return ''
 const counts=['整面保留 '+c.whole.toLocaleString(),'跨线 '+c.cut.toLocaleString(),'移除 '+c.discard.toLocaleString()]
 if(kind==='hair')counts.push('发束 '+c.hair.toLocaleString())
 if(kind==='hair'&&trimHair&&Number.isFinite(c.keptHair))counts.push('截后发束 '+c.keptHair.toLocaleString())
 if(c.fill>0)counts.push('补段 '+Math.round(c.fill)+'°')
 return '源模面数 · '+counts.join(' · ')
}
function showHeight(){
 const el=$('heightStatus')
 const fit=!dirty&&!meta?.error&&meta?.neckFit
 el.hidden=!model
 if(!model){el.textContent='';return}
 const mode=shift===null?'自动':'手动'
 if(!fit){
  el.textContent=loading?mode+'定位中…':dirty?'更新预览后显示颈部调整':shift===null?'取消自动匹配可手动调整高度。':'拖动滑块调整头部高度。'
  return
 }
 const parts=[fit.method==='manual'?'手动高度':fit.method==='uncut_profile'?'游戏肩线与下颌定位':'自动定位']
 if(fit.gameBody)parts.push('下巴至肩线 '+fit.gameBody.targetGap.toFixed(3)+' · 游戏基准 '+fit.gameBody.nativeGap.toFixed(3))
 if(Number.isFinite(fit.coverage))parts.push('原生上沿复用 '+Math.round(fit.coverage*100)+'%')
 parts.push(fit.compressedPoints?'颈部调整 '+fit.compressedPoints.toLocaleString()+' 个顶点':'颈部未压缩')
 el.textContent=parts.join(' · ')
}
function refresh(){
 if(dirty&&diagnosticView){resetDiagnostics();right.draw()}
 const wait=busy||loading, no=wait||!model, invalid=no||dirty||!meta?.ticket
 const bald=kind==='bald'
 showDrive(wait,invalid)
 showHeight()
 $('make').disabled=invalid||!ready
 for(const id of ['game','verify','report28','browse','manager','open','model','kind','file','name','mod','install','cover','clearCover','storage','update','plans','last'])$(id).disabled=wait
 $('tools').disabled=$('heightTools').disabled=$('save').disabled=no
 $('shift').disabled=shift===null
 $('hairTools').disabled=no||bald;$('hairTools').hidden=bald;$('baldNote').hidden=!bald
 $('paintBox').hidden=bald
 $('undo').disabled=no||!historyCuts.length;$('redo').disabled=no||!future.length
 $('material').disabled=invalid||!ready
 $('weight').disabled=$('swing').disabled=invalid||!meta?.hair
 // Keep the preview inspectable even when the quality gate blocks export.
 $('hair').disabled=no||dirty||!meta?.hair
 if(meta?.hairInfo?.fringe?.active===0)$('swing').disabled=true
 $('retry').hidden=wait||!model||pendingBrush||(!dirty&&!!meta?.ticket)
 $('confirmPaint').hidden=!pendingBrush||bald
 $('confirmPaint').disabled=$('confirmPaintInline').disabled=no||!pendingBrush||bald
 $('confirmPaint').textContent=loading?'正在更新预览…':'确认涂选并预览'
 $('paintRepair').hidden=no||bald||pendingBrush||!/(涂选|发束分组|选区|同一面)/.test($('error').textContent+' '+$('hairInfo').textContent)
 $('clearPaint').disabled=!paint.hair.length&&!paint.skin.length
 $('clearParts').disabled=!Object.keys(parts).length
 $('hairState').textContent=bald?'原生发型':!meta?'自适应':(meta.hairFaces||0).toLocaleString()+' 面'
 $('save').title='保存模型、表情设置、五官定位、姿态、裁线、颈部选点、发束涂选和人物卡设置'
 $('pickSkin').disabled=no||!sourcePose||pendingBrush
 $('resetSkin').disabled=no||pendingBrush
 showSeed()
 showDiagnostics(wait)
 where()
}
async function task(fn,label='正在处理'){
 if(busy||loading)return
 busy=true;notify('');progress(label);refresh()
 try{await autoJob;return await fn()}catch(e){notify(e.message,true)}
 finally{busy=false;progress('');refresh()}
}
const mean=()=>levels.reduce((a,b)=>a+b,0)/12
const opt=()=>({key:model,kind,drive,capture:'force',...(skinSeed===null?{}:{skinSeed}),trimHair:kind==='hair'&&trimHair,landmarks:isD5()?copyMarks(landmarks):[],levels:[...levels],slope,shift,neckTrim,angles:[...angles],offset:[...offset],scale:factor,strength,rootHold,parts:{...parts},paint})
const editState=()=>({...opt(),trimHair})
function record(){unsavedPlan=true;historyCuts.push(editState());if(historyCuts.length>50)historyCuts.shift();future=[]}
function resetPose(){angles=[0,0,0];offset=[0,.07,0];factor=1}
function defaults(){levels=Array(12).fill(-.27);slope=.34}
function setOptions(o){
 const previous=kind
 kind=o.kind;drive=compatibleDrive(o.drive);levels=[...o.levels];slope=o.slope;shift=o.shift??null;neckTrim=o.neckTrim??0;angles=[...o.angles];offset=[...o.offset];factor=o.scale
 trimHair=o.trimHair===true
 skinSeed=Number.isInteger(o.skinSeed)&&o.skinSeed>=0?o.skinSeed:null
 if(previous!==kind)$('sourceHair').value='zones'
 landmarks=isD5()&&validMarks(o.landmarks)?copyMarks(o.landmarks):[]
 strength=o.strength??1;rootHold=o.rootHold??.5;parts={...o.parts};paint=o.paint||{hair:[],skin:[]}
 if(kind==='bald')brush('off')
 partList();display()
}
function restoreStack(from,to){
 if(!model||!from.length||busy||loading||drag)return
 unsavedPlan=true;to.push(editState());setOptions(from.pop());update(false,false,null,true)
}
$('undo').onclick=()=>restoreStack(historyCuts,future)
$('redo').onclick=()=>restoreStack(future,historyCuts)
function display(){
 displayPoint()
 const h=shift??meta?.fit
 $('drive').value=drive;$('kind').value=kind
 $('autoHeight').checked=shift===null;$('shift').disabled=shift===null
 $('neckAuto').hidden=shift!==null;$('shift').hidden=shift===null
 $('neckTrim').value=Math.round(neckTrim*100)
 $('trimValue').textContent=(neckTrim>0?'+':'')+Math.round(neckTrim*100)+'%'
 for(const button of $('neckPresets').querySelectorAll('[data-trim]')){
  const on=+button.dataset.trim===Math.round(neckTrim*100)
  button.classList.toggle('selected',on)
  button.setAttribute('aria-pressed',String(on))
 }
 $('shift').value=h??0;$('lift').textContent=h==null?'待计算':(h>=0?'+':'')+h.toFixed(3)
 $('depth').value=mean();$('value').textContent=mean().toFixed(3)
 $('slope').value=slope;$('tilt').textContent=slope.toFixed(2)
 $('strength').value=strength;$('amp').textContent=Math.round(100*strength)+'%'
 $('rootHold').value=rootHold;$('hold').textContent=Math.round(100*rootHold)+'%'
 $('paintCount').textContent=paint.hair.length+paint.skin.length?' · '+(paint.hair.length+paint.skin.length).toLocaleString()+' 面':''
 for(const [i,v] of [...angles,...offset,factor].entries())$('p'+i).value=v
}
function displayPoint(){
 const value=levels[+$('pointIndex').value]
 $('pointHeight').value=value
 $('pointHeightValue').textContent=value.toFixed(3)
}
const source=renderer($('src'),$('ink'),true),right=renderer($('view'),$('overlay'),false)
const draw=()=>{source.draw();right.draw()}
function legend(){
 const active=[]
 if($('weight').checked)active.push('蓝色固定 · 青绿过渡 · 橙色可动')
 if($('poseCheck').value&&isD5())active.push('眼球示意，游戏内由原生眼骨控制')
 if($('swing').checked)active.push('按骨骼权重试摆，未模拟碰撞')
 if($('material').checked)active.push('头部遮蔽与法线、身体原生遮蔽 · 近似光照')
 $('legend').textContent=active.join('。')
}
function partList(){
 const box=$('parts');box.replaceChildren()
 for(const part of info?.parts||[]){
  const label=document.createElement('label'),span=document.createElement('span'),sel=document.createElement('select')
  span.textContent=part.name.split(' · ')[0].slice(0,24)+' · '+part.faces.toLocaleString()+' 面'
  span.title=part.name
  for(const [title,v] of [[part.tag?'自动 · 发':'自动',''],['发束','hair'],['头部','skin']])sel.add(new Option(title,v))
  sel.value=parts[part.id]||''
  sel.onchange=()=>{record();if(sel.value)parts[part.id]=sel.value;else delete parts[part.id];$('sourceHair').value='color';update()}
  label.append(span,sel);box.append(label)
 }
}
function brush(mode){
 if(mode!=='off'&&seedPicking)pickSeed(false)
 brushMode=mode
 document.querySelectorAll('[data-brush]').forEach(el=>el.classList.toggle('selected',el.dataset.brush===mode))
 if(mode!=='off'){picking=false;$('pick').classList.remove('active');if($('sourceHair').value==='solid')$('sourceHair').value='color'}
 $('ink').classList.toggle('painting',mode!=='off')
 showCapture(busy||loading);source.draw()
}
function commitPaint(ids,mode){
 if(busy||loading||!baseMask||kind==='bald')return
 record()
 const a=new Set(paint.hair),b=new Set(paint.skin)
 for(const i of ids){
  a.delete(i);b.delete(i)
  if(mode==='hair')a.add(i);else if(mode==='skin')b.add(i)
 }
 paint={hair:[...a],skin:[...b]}
 faceMask=baseMask.slice()
 for(const i of a)faceMask[i]=1
 for(const i of b)faceMask[i]=0
 source.layers();display()
 dirty=true;pendingBrush=true;$('state').textContent='待确认涂选';$('empty').textContent='请点击底部「确认涂选并预览」'
 $('error').textContent=$('warning').textContent=''
 refresh();scheduleSave()
}
function confirmPaint(){
 if(!pendingBrush||busy||loading||drag)return
 brush('off');$('sourceHair').value='zones';$('paintBox').open=false
 $('srcPane').querySelector('.controls').scrollTop=0
 return update()
}
$('confirmPaint').onclick=$('confirmPaintInline').onclick=confirmPaint
for(const el of document.querySelectorAll('[data-brush]'))el.onclick=()=>brush(el.dataset.brush)
$('paintBox').ontoggle=()=>{if(!$('paintBox').open)brush('off')}
$('paintRepair').onclick=()=>{
 if($('viewPane').classList.contains('expanded'))$('viewPane').querySelector('[data-max]').click()
 $('paintBox').open=true;$('sourceHair').value='color';brush('hair')
 requestAnimationFrame(()=>$('paintBox').scrollIntoView({block:'nearest'}))
}
$('clearPaint').onclick=()=>{record();paint={hair:[],skin:[]};brush('off');update()}
$('clearParts').onclick=()=>{record();parts={};partList();update()}
$('brushSize').oninput=()=>{$('brushValue').textContent=$('brushSize').value+' px'}
$('sourceHair').onchange=()=>{showCapture(busy||loading);source.draw()}

function showSeed(){
 $('pickSkin').textContent=seedPicking?'取消点选':skinSeed===null?'点选颈部皮肤':'重选颈部皮肤'
 $('pickSkin').setAttribute('aria-pressed',String(seedPicking))
 $('resetSkin').hidden=skinSeed===null
 $('skinHint').hidden=!seedPicking
 $('sourceHair').disabled=seedPicking
 $('captureKey').hidden=!model||!seedPicking&&$('sourceHair').value!=='zones'||brushMode!=='off'
 $('hairKey').hidden=seedPicking||kind==='bald'
 $('ink').classList.toggle('seeding',seedPicking)
}
function pickSeed(on){
 if(on){
  brush('off');picking=false;$('pick').classList.remove('active')
  $('skinHint').textContent=(kind==='hair'?'已临时隐藏发束。':'')+'点选裁线上方、靠近裁线的正面颈部皮肤，避开衣领和头发。拖动旋转，Esc 取消。'
 }
 seedPicking=on;showSeed();source.draw()
}
function applySeed(id){
 if(busy||loading||drag||pendingBrush)return
 if(id!==null&&(!Number.isInteger(id)||id<0||id>=meta.raw||faceMask[id])){
  notify('请点击可见的颈部皮肤，避开发束。');return
 }
 pickSeed(false)
 if(id===skinSeed)return
 record();skinSeed=id;source.draw();update()
}
$('pickSkin').onclick=()=>pickSeed(!seedPicking)
$('resetSkin').onclick=()=>applySeed(null)

// The diagnostic layer never changes geometry, the saved plan or its ticket.
// "Before" is explicitly a set of previous markers over the final mesh.
function diagnosticPoints(){
 const d=meta?.diagnostics
 return (diagnosticView==='before'?d?.beforePoints:d?.points)||[]
}
function showDiagnostics(wait){
 const d=meta?.diagnostics,on=!!diagnosticView,prior=diagnosticView==='before'
 $('diagnostic').hidden=dirty||!!meta?.error||!d
 $('diagKey').hidden=$('diagnostic').hidden||!on
 if($('diagnostic').hidden)return
 const folds=d.beforeFold||d.afterFold,changes=d.attempts||d.before!==d.after||d.beforeFold!==d.afterFold
 const count=(a,b)=>changes?(a||0)+' → '+(b||0):String(b||0)
 $('diagStats').textContent='穿插 '+count(d.before,d.after)+' 对'+(folds?' · 方向异常 '+count(d.beforeFold,d.afterFold)+' 面':'')
 $('diagStats').classList.toggle('warn',!!(d.after||d.afterFold))
 $('diagnose').setAttribute('aria-pressed',String(on))
 $('before').setAttribute('aria-pressed',String(prior))
 $('before').hidden=!d.beforePoints?.length||!changes
 $('locate').hidden=!d.points?.length&&!d.beforePoints?.length
 $('locate').textContent=d.points?.length&&!prior?'定位问题':'定位修复区'
 $('before').textContent=prior?'查看当前':'修复前标记'
 for(const id of ['diagnose','locate','before'])$(id).disabled=wait
 $('pointKey').textContent=prior?'修复前位置':'问题点'
 $('pointKey').hidden=!diagnosticPoints().length
 const a=meta.attachment
 const attachment=a?(a.manual?'手动选区':'自动选区')+' · '+(a.mode==='rim'?'原有边缘':a.closed?'闭合裁线':'局部皮肤弧')+'。':''
 const note=on?[attachment,d.message===meta.issue?'':d.message,d.attempts?'尝试 '+d.attempts+' 次。':'',prior?'红圈仅标注修复前位置，网格为当前结果。':''].filter(Boolean).join(' '):''
 $('diagNote').textContent=note
}
function resetDiagnostics(){
 diagnosticView='';issueIndex=0
 if(diagnosticHair){
  for(const [id,v] of Object.entries(diagnosticHair))$(id).checked=v
  diagnosticHair=null;legend()
 }
}
function diagnose(view,focus=false){
 if(!meta?.diagnostics||dirty||loading||busy||drag)return
 if(!view)resetDiagnostics()
 else{
  if($('poseCheck').value){
   right.inspect(null);$('poseCheck').value='';$('rightTitle').textContent='接合预览'
  }
  if(view!==diagnosticView)issueIndex=0
  diagnosticView=view
  if(focus){
   if(!diagnosticHair)diagnosticHair={hair:$('hair').checked,swing:$('swing').checked,weight:$('weight').checked}
   $('hair').checked=$('swing').checked=$('weight').checked=false;legend()
   right.focusProblem(diagnosticPoints(),issueIndex++)
   $('full').classList.remove('selected');$('neck').classList.remove('selected')
   if($('sync').checked)document.querySelector('.views .selected')?.classList.remove('selected')
  }
 }
 refresh();right.draw()
}
$('diagnose').onclick=()=>diagnose(diagnosticView?'':'current')
$('before').onclick=()=>diagnose(diagnosticView==='before'?'current':'before')
$('locate').onclick=()=>diagnose(diagnosticView==='before'||!meta.diagnostics.points?.length?'before':'current',true)

async function checkMaterial(){
 if(!$('material').checked||!meta?.ticket||!ready){draw();return}
 if(materialTicket!==meta.ticket){
  try{
   await request('materials',JSON.stringify({...opt(),ticket:meta.ticket,checkedGame:$('game').value}))
   await right.materials('/'+model+'/occlusion','/'+model+'/normal','/'+model+'/bodyOcclusion')
   materialTicket=meta.ticket
  }catch(e){$('material').checked=false;notify('材质预检失败。'+e.message,true)}
 }
 legend();draw()
}
$('material').onchange=()=>task(async()=>{if($('material').checked)$('white').checked=false;await checkMaterial();legend()},'计算材质')
async function update(initial=false,suggest=false,resetPoint=null,exactCut=false){
 if(!model||loading)return
 if(seedPicking)pickSeed(false)
 if(diagnosticView){resetDiagnostics();right.draw()}
 clearTimeout(saveTimer)
 if(!busy)progress('更新预览')
 loading=true;dirty=true;message='';refresh();display()
 $('empty').textContent='正在计算接合…';$('state').textContent='正在检查截取结果'
 $('error').textContent=$('warning').textContent=$('stats').textContent=''
 try{
  await autoJob
  const o=opt(),buf=await (await post('preview',JSON.stringify({...o,suggest,sourcePose,resetPoint,exactCut}))).arrayBuffer()
  const n=new Uint32Array(buf,0,1)[0]
  meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,4,n)));levels=meta.levels;slope=meta.slope
  if(meta.cut28){
    historyCuts.push({...editState(),levels:[...meta.cut28.levels],slope:meta.cut28.slope})
    if(historyCuts.length>50)historyCuts.shift()
    future=[]
  }
  // Adopt the checked rigid transform atomically with the mesh and ticket.
  if(meta.ticket&&meta.pose27?.angles){
   angles=[...meta.pose27.angles]
   if(meta.pose27.offset)offset=[...meta.pose27.offset]
  }
  baseOpt=opt()
  display()
  const header=4+Math.ceil(n/4)*4, rightCount=meta.error?0:meta.hair?3:2
  let cursor=header,vertices=0
  for(let i=0;i<rightCount+(meta.reuseSource?0:1);i++){
   const [v,t]=new Uint32Array(buf,cursor,2);vertices=v;cursor+=8+36*v+4*t
  }
  check(buf.byteLength===cursor+meta.raw+(meta.hair?vertices*32:0),'预览数据不完整，请重算')
  baseMask=new Uint8Array(buf.slice(cursor,cursor+meta.raw));faceMask=baseMask.slice()
  boneData=meta.hair?new Float32Array(buf.slice(cursor+meta.raw)):null
  let at=header
  if(!meta.reuseSource){at=await source.upload(buf,at,1,initial);sourcePose=meta.sourcePose}
  else source.layers()
  if(!meta.hair){$('swing').checked=$('weight').checked=false}
  if(meta.hairInfo?.fringe?.active===0)$('swing').checked=false
  materialTicket=''
  $('poseCheck').value='';$('rightTitle').textContent='接合预览'
  await right.upload(buf,at,rightCount,initial)
  if(initial)framing(false)
  const painted=pendingBrush&&kind==='hair'
  pendingBrush=false
  $('hint').textContent=''
  $('empty').textContent=!meta.error?'':isD5()&&meta.d5?'请在左侧放大核对五官位置':
   skinSeed!==null?'请重选颈部皮肤或恢复自动选择':/皮肤|前颈边界/.test(meta.error)?'请点选左侧的颈部皮肤':'请调整裁切位置'+(kind==='hair'?'或发束分组':'')
  $('error').textContent=meta.error||meta.issue
  $('warning').textContent=meta.warning||''
  $('state').textContent=meta.ticket?'截取检查通过':'需要调整'
  if(painted&&meta.ticket)notify('发束涂选已确认，接合预览已更新。')
  $('state').classList.toggle('warn',!meta.ticket)
  $('stats').textContent=meta.error?'':'头部 '+meta.tri.toLocaleString()+' 面 · '+(meta.hair?'源模发束':kind==='bald'?'游戏发型':'未分离发束')+(meta.cached?' · 已复用预览':'')
  $('captureStats').textContent=captureSummary(meta)
  $('status').textContent=meta.raw.toLocaleString()+' 面 · '+(meta.auto?'已自动校正':'请手动校正朝向')
 if(meta.drive&&Number.isFinite(meta.driveTri))$('stats').textContent+=' · 驱动头部 '+meta.driveTri.toLocaleString()+' 面 · '+meta.driveFrames+' 组动作'
  const {active,below}=meta.hairInfo?.fringe||{}
  const fringe=Number.isFinite(active)?(active>0?'裁线下可动 '+active.toLocaleString()+' / '+(below??active).toLocaleString()+' 个顶点。':'当前发束固定。'):''
  const h=meta.hairClearance
  const clearance=h?.shifted?'肩颈避让已调整 '+h.shifted.toLocaleString()+' 个顶点。':''
  const remain=h?.insideAfter?'仍有 '+h.insideAfter.toLocaleString()+' 个顶点可能穿入身体，请从侧后方检查。':''
  const extra=meta.hairInfo?.completion26?.added||0
  $('hairInfo').textContent=[extra?'自动补全 '+extra.toLocaleString()+' 面。':'',fringe,clearance,remain,...(meta.hairInfo?.warnings||[])].filter(Boolean).join(' ')
  if($('material').checked&&meta.ticket)await checkMaterial()
  legend();dirty=false
 }catch(e){sourcePose='';right.clear();$('empty').textContent='预览失败';$('state').textContent='需要重试';$('error').textContent=e.message}
 finally{loading=false;if(!busy)progress('');refresh();if(!dirty&&(meta?.ticket||unsavedPlan))scheduleSave()}
}
$('retry').onclick=()=>update()
function cardFields(){
 return {name:$('name').value,file:$('file').value,mod:$('mod').value,cover:savedCover,coverName}
}
function showThumb(data='',name=''){
 savedCover=data;coverName=name
 $('thumb').hidden=$('clearCover').hidden=!data
 if(data)$('thumb').src='data:image/'+(data.startsWith('/9j/')?'jpeg':'png')+';base64,'+data
 else $('thumb').removeAttribute('src')
 $('thumb').title=name
}
function saveInfo(title='',auto=false){
 return request('save',JSON.stringify({...opt(),...cardFields(),title,auto}))
}
function scheduleSave(){
 clearTimeout(saveTimer)
 if(!model)return
 needsSave=true
 const revision=++saveGeneration
 saveTimer=setTimeout(()=>{
  // A dialog may be committing a named plan while the last auto-save
  // timer is still pending. The local server accepts one writer at a time.
  if(loading||busy||drag||panel.inert){scheduleSave();return}
  autoJob=autoJob.then(async()=>{
   if(revision!==saveGeneration)return
   await saveInfo('',true)
   if(revision===saveGeneration){needsSave=false;$('last').hidden=false}
  }).catch(e=>notify('未能保存上次编辑。'+e.message,true))
 },450)
}
function changedCard(){
 message='';if(model)unsavedPlan=true
 scheduleSave();where()
}
window.addEventListener('beforeunload',e=>{
 if(needsSave||loading||busy||drag?.changed||drag?.ids?.size){e.preventDefault();e.returnValue=''}
})
function switchEdit(action){
 if(!model||!unsavedPlan)return action()
 openBox('切换前保留当前编辑？')
 node('p','上次编辑只有一个自动存档。切换后可能被覆盖。另存方案可保留当前头模、五官定位、裁线、发束和人物卡设置。')
 const input=node('input','');input.maxLength=80;input.value=$('file').value||info.filename
 const row=node('div','');row.className='decisions'
 button('另存后继续',async()=>{
  await saveInfo(input.value.trim());unsavedPlan=false
  dlg.close();await action()
 },row).className='primary'
 button('放弃并继续',async()=>{dlg.close();await action()},row)
 button('取消',()=>dlg.close(),row)
 input.focus();input.select()
}
function replaceModel(data){
 resetDiagnostics();seedPicking=false;skinSeed=null
 clearTimeout(saveTimer);saveGeneration++;unsavedPlan=false;needsSave=false
 $('pointBox').open=false;$('pointIndex').value='0'
 landmarks=[]
 info=data;model=info.key;sourcePose='';meta=null;baseOpt=null;pendingBrush=false;faceMask=baseMask=boneData=null;historyCuts=[];future=[];dirty=true
 source.clear();right.clear()
 $('modelFile').textContent=$('modelFile').title=info.filename
 $('notice').textContent=(info.warnings||[]).join(' ')
 $('hint').textContent='正在生成预览';$('empty').textContent='等待裁切'
 $('warning').textContent=$('error').textContent=$('stats').textContent=$('hairInfo').textContent=''
 $('state').textContent='等待计算';$('status').textContent='正在校正模型'
 $('cover').value='';$('name').value=info.card?.name??'五十嵐 美和'
 $('file').value=info.card?.file??info.proposed;$('mod').value=info.card?.mod??info.proposed
 showThumb(info.card?.cover,info.card?.coverName)
 $('install').checked=false;$('sourceHair').value='solid'
 for(const k of ['white','band','weight','lines','material','swing'])$(k).checked=false
 $('hair').checked=true;$('sync').checked=true
 $('partsBox').open=false;$('paintBox').open=false;$('light').value=0
 picking=false;$('pick').classList.remove('active');brush('off')
 if(data.options)setOptions(data.options)
 else{defaults();resetPose();shift=null;neckTrim=0;strength=1;rootHold=.5;parts={};paint={hair:[],skin:[]};partList();display()}
 $('sourceHair').value='zones'
 framing(false);source.turn(0,0);right.turn(0,0)
 document.querySelectorAll('.views button').forEach((b,i)=>b.classList.toggle('selected',i===0))
}
function loadModel(f){
 if(!f||loading||busy||drag)return
 $('model').value=''
 if(!/\.glb$/i.test(f.name)||!f.size)return notify('请选择有效的 GLB 文件',true)
 if(f.size>=160*1024**2)return notify('请使用小于 160 MiB 的 GLB',true)
 return switchEdit(()=>task(async()=>{
  const data=await (await post('import',f,{'X-Model-Name':encodeURIComponent(f.name)})).json()
  replaceModel(data)
  await update(true,true)
 },'正在导入模型'))
}
$('model').onchange=()=>loadModel($('model').files[0])
for(const name of ['dragover','drop'])window.addEventListener(name,e=>e.preventDefault())
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')}
$('drop').ondragleave=()=>$('drop').classList.remove('over')
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');loadModel(e.dataTransfer.files[0])}
$('poseCheck').onchange=()=>task(async()=>{
 resetDiagnostics()
 const pose=$('poseCheck').value
 try{
  const bytes=pose?await(await post('pose',JSON.stringify({...opt(),ticket:meta.ticket,pose}))).arrayBuffer():null
  right.inspect(bytes);legend()
  $('rightTitle').textContent=pose?'动作检查':'接合预览'
 }catch(e){right.inspect(null);$('poseCheck').value='';$('rightTitle').textContent='接合预览';throw e}
},'载入动作预览')
for(const btn of $('d5Quick').children)btn.onclick=()=>{
 if(!isD5()||$('poseCheck').disabled||$('poseCheck').value===btn.dataset.pose)return
 $('poseCheck').value=btn.dataset.pose
 $('poseCheck').onchange()
}
$('drive').onchange=()=>{
 if(model)record()
 $('drive').value=drive=compatibleDrive($('drive').value)
 if(!isD5())landmarks=[]
 refresh();if(model)update()
}
$('trimHair').onchange=()=>{
 if(kind!=='hair')return
 if(model)record()
 trimHair=$('trimHair').checked
 $('sourceHair').value='zones'
 refresh();if(model){source.draw();update()}
}
$('kind').onchange=()=>{
 if(model)record()
 kind=$('kind').value
 if(!model&&kind==='bald')$('drive').value=drive='generic'
 landmarks=[]
 if(kind==='bald')brush('off')
 $('sourceHair').value='zones'
 refresh();if(model)update()
}
for(const b of $('neckPresets').querySelectorAll('[data-trim]'))b.onclick=()=>{
 const v=+b.dataset.trim/100
 if(neckTrim===v)return
 record();neckTrim=v;display();update()
}
$('autoHeight').onchange=()=>{
 // Preserve the full precision of the automatic pose until a real slider edit.
 record();shift=$('autoHeight').checked?null:meta?.fit??0
 update()
}
$('pick').onclick=()=>{if(seedPicking)pickSeed(false);brush('off');$('pick').classList.toggle('active',picking=!picking)}
$('reset').onclick=()=>{record();defaults();update(false,true)}
for(let i=0;i<12;i++){
 const side={0:'正面',3:'左侧',6:'背面',9:'右侧'}[i]
 $('pointIndex').add(new Option(i*30+'°'+(side?' · '+side:''),String(i)))
}
$('pointBox').ontoggle=()=>{
 if($('pointBox').open){
  if(brushMode!=='off')brush('off')
  if(pendingBrush)update()
  $('pointBox').scrollIntoView({block:'nearest'})
 }
 displayPoint();source.draw()
}
$('pointIndex').onchange=()=>{
 displayPoint()
 const angle=+$('pointIndex').value
 source.turn(-angle*Math.PI/6,0)
 if($('sync').checked)right.syncFrom(source)
 document.querySelectorAll('.views button').forEach(b=>b.classList.toggle('selected',!b.dataset.p&&(+b.dataset.y+angle*30)%360===0))
}
$('resetPoint').onclick=()=>{record();update(false,false,+$('pointIndex').value)}
$('smoothPoint').onclick=()=>{
 const i=+$('pointIndex').value
 record();levels[i]=(levels[(i+11)%12]+2*levels[i]+levels[(i+1)%12])/4
 update()
}
$('restore').onclick=()=>{record();if(angles.some(Boolean)||factor!==1)landmarks=[];resetPose();update()}
for(const [i,label] of ['左右转向 °','俯仰 °','侧倾 °','左右位置','上下位置','前后位置','等比缩放'].entries()){
 const l=document.createElement('label');l.textContent=label
 const el=document.createElement('input');el.type='number';el.step=i<3?0.5:.025;el.id='p'+i;l.append(el);$('pose').append(l)
 el.onchange=()=>{
  const v=el.valueAsNumber
  if(!Number.isFinite(v)){display();return}
  record()
  if(i<3){if(angles[i]!==v)landmarks=[];angles[i]=v}
  else if(i<6)offset[i-3]=v
  else{const k=Math.max(.02,Math.min(49,v));if(k!==factor)landmarks=[];factor=k}
  update()
 }
}
for(const k of ['depth','slope','shift','neckTrim','rootHold','strength','pointHeight']){
 const el=$(k)
 let startedSlide=false
 el.oninput=()=>{
  if(!startedSlide){record();startedSlide=true}
  dirty=true
  const v=+el.value
  if(k==='depth'){const delta=v-mean();levels=levels.map(t=>Math.max(-1.6,Math.min(1.4,t+delta)))}
  else if(k==='slope')slope=v
  else if(k==='pointHeight')levels[+$('pointIndex').value]=v
  else if(k==='shift')shift=v
  else if(k==='neckTrim')neckTrim=v/100
  else if(k==='rootHold')rootHold=v
  else strength=v
  display();refresh();draw()
 }
 el.onchange=()=>{startedSlide=false;update()}
 el.onblur=()=>{startedSlide=false}
}
function framing(close){
 $('full').classList.toggle('selected',!close);$('neck').classList.toggle('selected',close)
 right.frame(close)
 if($('sync').checked)source.syncFrom(right)
}
$('full').onclick=()=>framing(false);$('neck').onclick=()=>framing(true)
$('sync').onchange=()=>{if($('sync').checked)right.syncFrom(source)}
document.querySelectorAll('[data-y]').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('.views button').forEach(v=>v.classList.toggle('selected',v===b))
 source.turn(+b.dataset.y*Math.PI/180,(+b.dataset.p||0)*Math.PI/180)
 if($('sync').checked)right.syncFrom(source)
})
for(const k of ['lines','white','hair','band','light','weight','swing'])$(k).onchange=()=>{
 if(['hair','swing','weight'].includes(k))diagnosticHair=null
 if(k==='white'&&$('white').checked)$('material').checked=false
 if((k==='weight'||k==='swing')&&$(k).checked)$('hair').checked=true
 if(k==='hair'&&!$('hair').checked)$('weight').checked=$('swing').checked=false
 legend();draw()
}
function expand(btn){
 const on=$(btn.dataset.max).classList.toggle('expanded')
 $('desk').classList.toggle('maximized',on)
 btn.textContent=on?'还原':'放大'
}
for(const btn of document.querySelectorAll('[data-max]'))btn.onclick=()=>expand(btn)
window.addEventListener('keydown',e=>{
 if($('dialog').open||$('d5Dialog').open||$('desk').hidden||e.target.matches('input,select,textarea'))return
 if(e.key==='Escape'&&!drag){
  if(brushMode!=='off')brush('off')
  else if(seedPicking)pickSeed(false)
  else if(picking){picking=false;$('pick').classList.remove('active')}
  else if(diagnosticView)diagnose('')
  else document.querySelector('.expanded [data-max]')?.click()
 }
 if(e.ctrlKey&&['z','y','s'].includes(e.key.toLowerCase())){
  e.preventDefault()
  $(e.key.toLowerCase()==='s'?'save':e.key.toLowerCase()==='y'||e.shiftKey?'redo':'undo').click()
 }
})
async function verify(){
 ready=false;$('ok').textContent='正在校验…'
 try{$('game').value=await request('check',$('game').value);const report=await json('diagnostics');const count=report.assets.filter(x=>x.status!=='exact').length;$('ok').textContent=count?'兼容通过 · '+count:'已核验';ready=true}
 finally{$('ok').classList.toggle('good',ready);if(!ready)$('ok').textContent='待核验'}
}
$('report28').onclick=()=>task(async()=>{
 const report=await json('diagnostics')
 if(meta){
  const {raw,tri,hairFaces,driveFrames,realCount,fit,slope,depth28,diagnostics:d,hairInfo:h}=meta
  report.preview={raw,tri,hairFaces,driveFrames,realCount,fit,slope,depth28,kind,drive,
   passed:!!meta.ticket&&!dirty,dirty,recovery:meta.cut28?.method,
   status:meta.error?'geometry':meta.issue?(meta.d5?'landmarks':'neck'):dirty?'pending':'ready',
   hair:{vertices:h?.vertices,below:h?.fringe?.below,active:h?.fringe?.active,added:h?.completion26?.added,reduced:h?.reduction28},
   neck:d&&{before:d.before,after:d.after,beforeFold:d.beforeFold,afterFold:d.afterFold,groups:d.groups}}
 }
 const blob=new Blob([JSON.stringify(report,null,2)],{type:'application/json'})
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='FacePort-M2.8-diagnostics.json';a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),5000)
},'导出诊断')
$('verify').onclick=()=>task(verify,'核验游戏资源')
$('game').oninput=()=>{
 ready=false;$('ok').classList.remove('good');$('ok').textContent='待核验'
 $('material').checked=false;materialTicket='';legend();refresh();draw()
}
$('browse').onclick=()=>task(async()=>{const s=await request('browse');if(s){$('game').value=s;$('game').oninput();await verify()}},'选择游戏目录')
$('open').onclick=()=>task(()=>request('open'),'打开本地成品')
$('install').onchange=()=>{message='';where()}
$('cover').onchange=()=>task(async()=>{
 const f=$('cover').files[0]
 if(!f)return
 try{
  check(f.size<=18*1024*1024,'请使用不超过 18 MiB 的封面')
  check(['image/png','image/jpeg'].includes(f.type),'请选择 PNG 或 JPG 图片')
  const img=await createImageBitmap(f)
  const size=img.width*img.height;img.close()
  check(size<=25000000,'封面不得超过 2500 万像素')
  showThumb(await encoded(f),f.name);changedCard()
 }catch(e){$('cover').value='';throw e}
},'检查自定义封面')
$('clearCover').onclick=()=>{$('cover').value='';showThumb();changedCard()}
for(const k of ['file','mod','name'])$(k).oninput=changedCard
$('make').onclick=()=>task(async()=>{
 const install=$('install').checked
 if(install&&!confirm('生成后复制人物卡和 Mod 到下列游戏目录，请先退出游戏。\n'+$('game').value+'\n'+$('file').value+'.png\n'+$('mod').value+'.zipmod'))return
 const text=await request('generate',JSON.stringify({...opt(),...cardFields(),ticket:meta.ticket,checkedGame:$('game').value,install}))
 message='已生成 '+$('file').value+'.png 和 '+$('mod').value+'.zipmod'
 notify(text,text.includes('未完成'));$('open').textContent='打开本次成品'
},'准备生成')
const dlg=$('dialog'),panel=$('dialogBody')
function openBox(title){
 panel.replaceChildren();$('dialogTitle').textContent=title;$('dialogMsg').textContent=''
 if(!dlg.open)dlg.showModal()
}
function node(tag,text,parent=panel){
 const el=document.createElement(tag);el.textContent=text;parent.append(el);return el
}
function button(text,action,parent=panel){
 const el=node('button',text,parent)
 el.onclick=async()=>{
  if(el.disabled||busy||loading)return
  panel.inert=true
  try{await autoJob;await action()}catch(e){$('dialogMsg').textContent=e.message}
  finally{panel.inert=false}
 }
 return el
}
$('closeDialog').onclick=()=>dlg.close()
$('save').onclick=()=>{
 openBox('保存方案')
 node('p','保存头模、表情设置、五官定位、裁线、颈部选点、发束、姿态和人物卡设置。重新载入时自动安装保持关闭。')
 const input=node('input','');input.maxLength=80;input.value=$('file').value
 const ok=button('保存新方案',async()=>{
  await saveInfo(input.value.trim());unsavedPlan=false;dlg.close();notify('方案已保存在本地')
 })
 ok.className='primary';input.focus();input.select()
 input.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)ok.click()}
}
function loadPlan(id){
 dlg.close()
 return switchEdit(()=>task(async()=>{
  const data=await json('load',{id})
  replaceModel(data)
  await update(true,false)
 },'正在恢复编辑'))
}
async function planList(){
 openBox('载入方案')
 const items=await json('plans')
 if(!items.length)node('p','没有已保存的方案。导入 GLB 后会自动记录上次编辑。')
 for(const item of items){
  const row=node('article',''),text=node('div',item.name,row)
  node('small',item.file+' · '+(item.kind==='hair'?'带发':'光头')+'\n'+item.time,text)
  button(item.available?'载入':'源模缺失',()=>loadPlan(item.id),row).disabled=!item.available
  button('移除',async()=>{
   if(confirm('将该方案移到本地备份目录？\n'+item.name)){
    await request('retire',JSON.stringify({id:item.id,confirmed:true}))
    if(item.id==='last')$('last').hidden=true
    await planList()
   }
  },row)
 }
}
$('plans').onclick=()=>task(planList,'读取本地方案')
$('last').onclick=()=>loadPlan('last')
$('storage').onclick=()=>task(async()=>{
 openBox('清理缓存')
 node('p','生成成功后自动清理中间文件，切换头模或退出工作台时回收预览。相同源模只保存一份。')
 const data=await json('cache')
 const mib=value=>(value/1048576).toFixed(1)+' MiB'
 node('p','源模、预览及生成过程文件共占用 '+mib(data.total))
 node('p','可以清理 '+data.count+' 项，共 '+mib(data.bytes)+'。将保留当前编辑、方案和备份所需的源模，以及全部正式成品。')
 const b=button('清理未使用的缓存',async()=>{
  if(confirm('永久清理 '+mib(data.bytes)+' 缓存及生成过程记录？此操作不能撤销。')){
   await json('cache',{confirmed:true,token:data.token});dlg.close();notify('已清理 '+mib(data.bytes))
  }
 })
 b.disabled=!data.count
},'读取缓存占用')
$('update').onclick=()=>task(async()=>{
 openBox('检查更新')
 const state=node('p','正在查询 GitHub 上的 Windows x64 正式版…')
 try{
  const data=await json('updates/check')
  state.textContent='当前版本 '+data.current+' · Windows x64'
  node('p',data.message)
  if(!data.token)return
  node('p','下载后校验签名。请保存方案，从通知区退出工作台，再双击 FacePort.exe 安装。程序会备份旧版文件，保留方案、源模和成品。')
  const b=button('下载并更新到 '+data.version+' · '+(data.size/1048576).toFixed(1)+' MiB',async()=>{
   $('dialogMsg').textContent='正在下载并验证签名…'
   const result=await json('updates/stage',{token:data.token,confirmed:true})
   b.remove();$('dialogMsg').textContent=''
   node('p',result.message);notify(result.message)
  })
  b.className='primary'
 }catch(e){state.textContent=e.message}
},'正在检查更新')
function applyMarks(points){
 if(busy||loading||!isD5()||!model||drag)return
 if(points.length&&!validMarks(points))return
 if(!landmarks.length&&!points.length)return
 record();landmarks=copyMarks(points);update()
}
const markEditor=featureEditor(applyMarks)
$('d5Edit').onclick=()=>{
 if(!busy&&!loading&&!dirty&&isD5()&&validMarks(meta?.d5?.points))markEditor.open(meta.d5)
}
$('d5Reset').onclick=()=>applyMarks([])
feedback.title='点击收起'
defaults();display();refresh()
task(async()=>{
 const c=await (await fetch('/config')).json()
 $('game').value=c.game;$('last').hidden=!c.last
 if(c.game)await verify()
},'准备本地工作台')

