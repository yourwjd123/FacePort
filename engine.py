from bridge import *
import editor
import sys,os,hashlib,subprocess,shutil,zipfile
import library as lib,native09
from PIL import Image
from neckchannels import BODY_DETAIL,BODY_SHA
base=ROOT/'runtime'
EXTRA=dict([
 (BODY_DETAIL,BODY_SHA),
 ('chara/oo_base','b69bf378af66cc9e254cd5384b17d300a78ac2fa37cac2dd406f6bbadd2edf45'),
 ('chara/00/so_hair_b_00','85062c9c0e9409769d7cc28a854a11086f0e9e8e9d3a0ba4fd9a37c1e200d1c6'),
 ('list/characustom/00','83e777a8945575f21ccbbca1d6a13822ff3549c540ff8375cd3d4573daf7aa3a'),
 ('chara/30/ft_skin_f_30','0fcae493bb1ee1c0c9886f7c58335f71e8707ac003f228c529acefb608d52264'),
 ('chara/00/ft_skin_b_00','a90de4a3b53ca654161d3806f2340644f636d8730ea1cd14e9c8cc019f424267')])
def verify_game(game):
 import compat28
 if not game or not game.is_absolute():raise ValueError('请先选择游戏根目录')
 if {k:v['sha256'] for k,v in compat28.profiles().items()}!={**native09.PIN,**EXTRA}:
  raise ValueError('原生资源清单与版本不符，请重新解压工作台。')
 return compat28.verify(game)
import projects,uuid,json,re
from datetime import datetime

class Model:
 auto_cache=True
 def __init__(self,raw,filename='头模.glb',progress=lambda s:None):
  self.final=None;self.raw=raw;self.groups={};self.recent={};self.cursor=0
  self.progress=progress;self.filename=Path(filename).name[:128] or '头模.glb'
  self.info={'parts':[],'warnings':[]}
  self.sha=hashlib.sha256(raw).hexdigest()
  self.key=uuid.uuid4().hex
  self.progress('读取模型和材质')
  A,f,T,tags=load(raw,self.info)
  self.progress('校正朝向和比例')
  A,self.auto=orient(A,f,T,self.info)
  self.data=A,f,T,tags
  self.progress('准备基础色贴图')
  tone=palette(A,T)
  self.info['sourceTone']=tone.tolist()
  self.base,_,body=bake(T,tone)
  self.dir=projects.begin(ROOT,self.key,self.sha,raw)
  try:self._textures(T,body)
  except BaseException:
   projects.release(self)
   raise

 def _textures(self,T,body):
  for name,img in [('body',body),('source',T)]:
   Image.fromarray(img).save(self.dir/(name+'.png'),compress_level=2)
  alpha=self.info.pop('alpha',None)
  self.alpha=alpha is not None
  if self.alpha:
   Image.fromarray(alpha).save(self.dir/'alpha.png',compress_level=1)
   image=Image.fromarray(T);image.putalpha(Image.fromarray(alpha))
   image.save(self.dir/'display.png',compress_level=1)

 def describe(self):
  stem=re.sub(r'[^\w. -]','_',Path(self.filename).stem).strip(' .')[:46] or 'FacePort'
  if not re.search(r'[a-zA-Z0-9一-鿿]',stem):stem='FacePort'
  taken={p.stem.casefold() for p in lib.OUT.glob('*/*') if p.is_file()}
  number=1
  while (stem+'_'+str(number).zfill(3)).casefold() in taken:number+=1
  return dict(key=self.key,auto=self.auto,filename=self.filename,alpha=self.alpha,
              proposed=stem+'_'+str(number).zfill(3),**self.info)

def packet(model,o):return editor.preview(model,o)
def generate(game,o,model):
 model.progress('核验姓名、封面和游戏资源')
 state=editor.checked(model,o)
 k='B' if o['kind']=='bald' else 'H'
 file=lib.safe(o['file']);mod=lib.safe(o['mod']);name=o['name'].strip()
 if not 0<len(name)<=48:raise ValueError('请填写 1 到 48 字人物姓名')
 cover=lib.decode(o.get('cover'))
 lib.validate_cover(cover)
 verify_game(game)
 stamp=lib.stamp()
 run=projects.begin_run(ROOT,stamp,model,file,mod)
 ok=False
 try:
  result=_build(game,o,model,state,k,file,mod,name,cover,stamp,run,run/'dev')
  ok=True
  return result
 finally:
  projects.finish_run(run,model,ok)

def _build(game,o,model,state,k,file,mod,name,cover,stamp,run,dev):
 model.progress('复核预览并准备导出贴图')
 (run/'curve.json').write_text(json.dumps(dict(state['params'],sha=model.sha,line=state['curve'],name=name,file=file,mod=mod),ensure_ascii=False),'utf8')
 for src in (ROOT/'templates').glob('*.py'):shutil.copyfile(src,run/src.name)
 if k=='B':
  shutil.copyfile(run/'bald.py',run/'build.py');shutil.copyfile(run/'bald_verify.py',run/'verifyA.py')
 editor.export(state,dev,game)
 if state['options'].get('drive')=='generic':
  import d5
  model.progress('装配动态表情并核对原生接口')
  d5.finish(state['stage'],dev)
 model.progress('核对导出网格')
 import preview
 with np.load(dev/'A.npz') as mesh:
  p,f,u,n=[mesh[k] for k in ('p','t','uv','n')]
 preview.T=np.asarray(Image.open(dev/'face.png'))
 Image.fromarray(np.hstack([preview.draw(p,f,a,sz=440,mode='source',attrs=u,ns=n,zoom=.76,center=(0,-.18,.15)) for a in [-1.34,0,1.34]])).save(dev/'AHD.png')
 (run/'source.py').write_text("import numpy as np\nfrom PIL import Image\nglbHash="+repr(model.sha)+"\ndef source():return None,None,None,np.asarray(Image.open('dev/source.png'))\n",'utf8')
 env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parent),FP_BASE=str(base),FP_GAME=str(game))
 with (run/'build.log').open('w',encoding='utf8') as log:
  for script in [run/'build.py',ROOT/'mips.py',ROOT/'audit.py']:
   model.progress({'build.py':'打包人物卡、头模与材质','mips.py':'回读分级贴图','audit.py':'检查资源冲突'}[script.name])
   if subprocess.run([sys.executable,'-B','-X','utf8','-u',str(script),str(game)],cwd=run,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).returncode:raise RuntimeError('构建校验未通过，请查看 '+str(run/'build.log'))
 rig=json.loads((dev/'binding40.json').read_bytes())
 model.progress('检查关联并保存到本地')
 folder=next((run/'成品/A').iterdir())
 card=lib.edit_card(next(folder.glob('*.png')).read_bytes(),name,cover)
 block=lib.validate(card)[2]['KKEx']
 refs=[lib.unpack(x) for x in lib.unpack(block)[lib.RES][1]['info']]
 z=next(folder.glob('*.zipmod'))
 guid=lib.manifest(z)['guid']
 assert all(x['ModID']==guid for x in refs) and len(refs)==(3 if k=='B' else 4)
 out=lib.OUT/stamp;stage=run/'verified';stage.mkdir()
 lib.write_new(stage/(file+'.png'),card)
 lib.write_new(stage/(mod+'.zipmod'),lib.rename_mod(z.read_bytes(),mod))
 assert lib.manifest(stage/(mod+'.zipmod'))['slots']==lib.info(card)['slots']
 (run/'hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.iterdir()}),'utf8')
 lib.OUT.mkdir(exist_ok=True);stage.rename(out)
 model.last=out
 msg='已保存到 '+str(out)
 if rig['mapped']<1:
  msg+='\n未找到可靠的面部对应区域，已保留原有绑定。请核对源模朝向与面部遮挡。'
 else:
  msg+='\n已绑定 '+format(rig['mapped'],',')+' 个面部顶点。请在女编中小幅调整五官，保存前检查闭眼与嘴角。' if state['options'].get('drive') else '\n已绑定 '+format(rig['mapped'],',')+' 个面部顶点。可在女编中小幅调整五官。'
 if o.get('install') is True:
  model.progress('复制到已核验的游戏目录')
  try:msg+='\n'+lib.install(game,out)
  except Exception as ex:msg+='\n安装未完成 '+str(ex)
 return msg


