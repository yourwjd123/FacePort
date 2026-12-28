'use strict'
;(()=>{
let rows=[],entry=null,backups=false,reading=false,editState=null,coverURL=null,localOnly=false
const gamePath=()=>ready&&!localOnly?$('game').value:''
const sizeText=n=>n>=1048576?(n/1048576).toFixed(1)+' MiB':Math.max(1,Math.round(n/1024))+' KiB'
const changed=()=>!!editState&&($('editFile').value!==editState.file||$('editName').value!==editState.name||!!$('editCover').files[0])
function canLeave(){return !changed()||confirm('当前修改尚未保存，放弃这些修改？')}
function indicator(){
 const dirty=changed()
 $('fileState').textContent=dirty?'有未保存的修改':entry?.state||entry?.reason||''
 $('fileState').classList.toggle('unsaved',dirty)
}
function guarded(fn){
 if(reading)return
 return task(async()=>{
  reading=true
  $('library').inert=true
  $('library').setAttribute('aria-busy','true')
  try{return await fn()}finally{
   reading=false
   $('library').inert=false
   $('library').removeAttribute('aria-busy')
  }
 })
}
async function call(op,params={}){
 return JSON.parse(await request('library',JSON.stringify({...params,op,checkedGame:gamePath()})))
}
function portrait(data,file=null){
 if(coverURL)URL.revokeObjectURL(coverURL)
 coverURL=file?URL.createObjectURL(file):null
 $('portrait').hidden=!(data||file)
 if(data||file)$('portrait').src=coverURL||'data:image/png;base64,'+data
 else $('portrait').removeAttribute('src')
}
function clearDetails(){
 entry=null;editState=null;portrait(null)
 $('fileFields').disabled=true
 $('fileFields').hidden=backups
 $('restoreTools').hidden=!backups
 $('restoreOriginal').disabled=$('restoreLocal').disabled=true
 for(const id of ['copy','push','delete','pair'])$(id).hidden=true
 $('editFile').value=$('editName').value=$('editCover').value=''
 $('meta').textContent=backups?'选择一条备份查看原路径。':'选择人物卡或 Mod 查看详情。'
 $('fileHint').textContent=backups?'还原到游戏前，需退出 HS2 和 Studio。':'编辑和移除前会在本地备份原件。移除只影响所选文件，仍被引用的 Mod 会保留。'
 $('edit').textContent='保存修改'
 indicator()
}
const hasIssue=r=>!['匹配','共享匹配','其他头模','原生'].includes(r.state)
const statusMatch=(r,value)=>({
 ok:r.state==='匹配'||r.state==='共享匹配',shared:r.state==='共享匹配',
 issue:hasIssue(r),card:r.kind==='.png',mod:r.kind==='.zipmod'
}[value]??true)
function paintList(){
 const term=$('search').value.trim().toLowerCase()
 const scope=$('scopeFilter').value
 const list=$('list')
 list.replaceChildren()
 const options=document.createDocumentFragment()
 for(const r of rows){
  if(scope&&r.scope!==scope)continue
  if(!backups&&!statusMatch(r,$('stateFilter').value))continue
  const label=backups?[r.stamp.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d).*$/,'$1-$2-$3 $4:$5:$6'),r.reason,r.path]
     :[r.scope,r.state,r.name,r.file+r.kind]
  if(!backups&&r.path!==r.file+r.kind){
   const folder=r.path.slice(0,-(r.file+r.kind).length-1)
   if(folder)label.push(folder)
  }
  const caption=label.filter(Boolean).join(' · ')
  if(![caption,r.path,r.guid,...(r.targets||[])].join(' ').toLowerCase().includes(term))continue
  const option=new Option(caption,r.key)
  option.title=r.scope+' · '+r.path
  option.classList.toggle('lib-problem',backups?!!r.blocked:hasIssue(r))
  options.appendChild(option)
 }
 list.appendChild(options)
 list.selectedIndex=-1
 if(entry?.key&&[...list.options].some(o=>o.value===entry.key))list.value=entry.key
 else if(!changed()&&!entry?.raw)clearDetails()
 $('counts').textContent='显示 '+list.options.length+' / '+rows.length+' '+(backups?'条记录':'个文件')
}
function resetFilters(){
 $('search').value=$('stateFilter').value=$('scopeFilter').value=''
}
async function reload(next=backups){
 $('counts').textContent='读取中…'
 let data
 try{data=await call(next?'backups':'list')}catch(e){
  if(next||!gamePath()){$('counts').textContent='读取失败，请刷新';throw e}
  localOnly=true
  data=await call('list')
  feedback.textContent='游戏目录读取失败，已切换到本地文件。'+e.message
 }
 if(next!==backups)resetFilters()
 backups=next;rows=data
 $('catalogTab').setAttribute('aria-pressed',String(!next))
 $('backupTab').setAttribute('aria-pressed',String(next))
 $('catalogTab').classList.toggle('selected',!next)
 $('backupTab').classList.toggle('selected',next)
 $('importBtn').hidden=$('stateFilter').hidden=next
 $('libRoot').textContent=gamePath()||'仅本地 · 核验游戏目录后可安装'
 $('libRoot').title=$('libRoot').textContent
 $('libHint').textContent=next?'备份由编辑、改名和移除操作自动创建。按时间从新到旧排列。':
   '共享 Mod 的人物卡会逐张核对头型、皮肤和发型。关联改名及整套安装仅适用于一张卡对应一个 Mod。'
 clearDetails()
 paintList()
}
function tab(open){
 $('desk').hidden=open;$('library').hidden=!open
 if($('actionbar'))$('actionbar').hidden=open
 const projectControls=document.querySelector('header .project')
 if(projectControls)projectControls.hidden=open
 $('manager').classList.toggle('active',open)
 $('workspace').classList.toggle('active',!open)
}
$('workspace').onclick=()=>{
 if(reading||!canLeave())return
 clearDetails();tab(false)
}
$('manager').onclick=()=>guarded(async()=>{
 if(!canLeave())return
 localOnly=false;tab(true);resetFilters()
 await reload(false)
})
for(const [id,next] of [['catalogTab',false],['backupTab',true],['reload',null]]){
 $(id).onclick=()=>guarded(async()=>{
  if(!canLeave())return
  if(id==='reload')localOnly=false
  await reload(next??backups)
 })
}
$('search').oninput=paintList
$('scopeFilter').onchange=$('stateFilter').onchange=paintList
function populate(row,info){
 clearDetails()
 entry=row
 $('fileFields').disabled=false
 $('editName').maxLength=row.kind==='.png'?48:70
 $('editName').value=info.name
 $('editFile').value=row.file
 editState={file:row.file,name:info.name,pic:info.pic}
 $('nameLabel').textContent=row.kind==='.png'?'游戏内姓名':'Mod 显示名'
 $('picLabel').hidden=row.kind!=='.png'
 portrait(info.pic)
 if(row.raw){
  $('edit').textContent='另存本地副本'
  $('meta').textContent='外部人物卡 · '+row.raw.name+'\n已读取卡内姓名，原文件不会被修改。'
  $('fileHint').textContent='仅保存人物卡，不会自动复制外部 Mod。'
 }else{
  $('pair').hidden=!row.canPair
  $('push').hidden=!row.canInstall
  $('delete').hidden=!row.canDelete
  $('copy').hidden=false
  $('copy').textContent=row.canPair?'复制整套到本地':'复制文件到本地'
  $('meta').textContent=[row.scope+' · '+row.path,sizeText(row.size),row.reason,info.guid||'原生头型或无头模引用',
   ...(row.related||[]).map(v=>'关联文件　'+v)].filter(Boolean).join('\n')
  if(row.canPair)$('fileHint').textContent='关联改名只更改两个文件的文件名。复制与安装使用已保存的版本。编辑和移除前会备份原件。'
  if(row.scope==='游戏'||row.canInstall)$('fileHint').textContent+=' 写入游戏前请退出 HS2 和 Studio。'
 }
 indicator()
}
$('list').onchange=()=>guarded(async()=>{
 if(!canLeave()){$('list').value=entry?.key||'';return}
 const row=rows.find(r=>r.key===$('list').value)
 clearDetails()
 if(!row)return
 if(backups){
  entry=row
  $('meta').textContent=[row.stamp+' · '+row.reason+' · '+sizeText(row.size),...row.targets,row.blocked].filter(Boolean).join('\n')
  $('restoreOriginal').disabled=!!row.blocked
  $('restoreLocal').disabled=false
  indicator()
  return
 }
 $('meta').textContent='正在读取…'
 try{populate(row,await call('read',{key:row.key}))}
 catch(e){clearDetails();$('list').selectedIndex=-1;throw e}
})
$('importBtn').onclick=()=>$('importFile').click()
$('importFile').onchange=e=>{
 const file=e.target.files[0]
 e.target.value=''
 if(!file)return
 guarded(async()=>{
  if(!canLeave())return
  check(/\.png$/i.test(file.name)&&file.size>0,'请选择一张 PNG 人物卡')
  check(file.size<119*1024**2,'人物卡过大，无法在工作台中读取')
  const info=await call('inspect',{raw:await encoded(file)})
  $('list').selectedIndex=-1
  populate({raw:file,file:file.name.slice(0,-4),kind:'.png'},info)
 })
}
$('editCover').onchange=()=>{
 portrait(editState?.pic,$('editCover').files[0])
 indicator()
}
$('editFile').oninput=$('editName').oninput=indicator
window.addEventListener('beforeunload',evt=>{
 if(changed()){evt.preventDefault();evt.returnValue=''}
})
for(const [id,op] of [['pair','pair'],['edit','edit'],['copy','copy'],['push','install'],['delete','delete'],['restoreOriginal','restore'],['restoreLocal','restore']])$(id).onclick=()=>guarded(async()=>{
 const row=entry
 check(row,'先选择一个文件')
 const action=row.raw?'import':op
 const file=$('editFile').value.trim()
 const name=$('editName').value===editState?.name?editState.name:$('editName').value.trim()
 const cover=$('editCover').files[0],checkedGame=gamePath()
 const restoring=action==='restore',asLocal=id==='restoreLocal'
 const usesPair=action==='install'||action==='pair'||(action==='copy'&&row.canPair)
 const writesGame=action==='install'||(action!=='copy'&&row.scope==='游戏'&&!asLocal)
 if(writesGame)check(checkedGame,'请先核验游戏路径')
 if(action==='pair')check(!cover&&name===editState.name,'关联改名只修改文件名。请先保存姓名或封面修改，或清除相应变动。')
 if(['copy','install','delete'].includes(action))check(!changed(),'当前有未保存的修改，请先保存或撤销后再操作。')
 const message=[$(id).textContent,row.raw?.name||row.scope+' · '+row.path]
 if(restoring)message.push(...row.targets,asLocal?'复制到新成品目录，保留原位置和备份。':'不会覆盖同名文件，保留备份。')
 if(usesPair)message.push(...(row.related||[]))
 if(['pair','edit','import'].includes(action))message.push('新文件名　'+file)
 if(['edit','import'].includes(action)){
  message.push($('nameLabel').textContent+'　'+name)
  if(cover)message.push('更换封面　'+cover.name)
 }
 if(writesGame)message.push('游戏目录　'+checkedGame)
 if(action==='delete')message.push('只移除所选文件，原件会保留在本地回收站。')
 if(!confirm(message.join('\n')+'\n确认继续？'))return
 const params={key:row.key,confirmed:true,peerKey:row.peerKey,paired:usesPair,file,name,asLocal}
 if(row.raw)params.raw=await encoded(row.raw)
 if(cover&&['edit','import'].includes(action))params.cover=await encoded(cover)
 check(entry===row&&gamePath()===checkedGame,'选择或路径已改变，请重试')
 const result=await call(action,params)
 clearDetails()
 if(asLocal||action==='import')resetFilters()
 try{await reload(asLocal?false:backups);feedback.textContent=result}
 catch(e){feedback.textContent=result+'\n列表刷新失败，请手动刷新。'+e.message}
})
})()

