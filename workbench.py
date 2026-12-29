"""FacePort 18 loopback UI. Single job at a time, progress and assets remain readable."""
import os
for env_name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
    os.environ[env_name]='1'
import argparse, json, threading, webbrowser, traceback, atexit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
import cv2
import engine,editor,projects,library as lib
import ph_library
from engine import Model,packet,generate,verify_game
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
config=ROOT/'game.txt'
target_file=ROOT/'target.txt'
def remember(value):
    if not target_file.exists() or target_file.read_text('utf8')!=value:
        projects.put(target_file,value.encode())

lock=threading.Lock()
game=model=None
status=''
def progress(text):
    global status
    status=text

def close_model():
    global model
    current,model=model,None
    projects.release(current)
    projects.sweep(engine.ROOT,exiting=True)
atexit.register(close_model)

def use_model(raw,filename,record=None):
    global model
    # Only commit after a successful parse, alignment, atlas and option check.
    new=Model(raw,filename,progress)
    try:
        result=new.describe()
        if record is not None:
            saved=dict(record['options'])
            if saved.get('drive') in ('full','lower'):
                saved.update(drive='generic',landmarks=[])
            saved.update(capture='force')
            options=editor.parameters(new,dict(saved,key=new.key))
            result.update(options=options,card=record['card'],target=record.get('target','hs2'))
        encoded=json.dumps(result,default=lambda v:v.tolist())
    except Exception:
        projects.release(new)
        raise
    old=model
    model=new
    projects.release(old)
    return encoded

class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime='text/plain; charset=utf-8',code=200):
        if isinstance(data,str):data=data.encode()
        self.send_response(code)
        for k,v in [('Content-Type',mime),('Content-Length',str(len(data))),('X-Frame-Options','DENY'),('Cache-Control','no-store'),('Cross-Origin-Resource-Policy','same-origin')]:
            self.send_header(k,v)
        self.end_headers()
        self.wfile.write(data)
    def js(self,data):
        return self.reply(json.dumps(data),'application/json')
    def log_message(self,fmt,*args):
        if self.path!='/progress':super().log_message(fmt,*args)
    def do_GET(self):
        if self.headers.get('Host')!=host:return self.send_error(403)
        path=self.path
        if path=='/':
            html=(ROOT/'index.html').read_text('utf-8-sig')
            return self.reply(html.replace('<!--manager-->',(ROOT/'manage.html').read_text('utf8')),'text/html; charset=utf-8')
        if path in ['/app.js','/live28.js','/manage.js','/renderer.js','/desk.css','/library.css']:
            return self.reply((ROOT/path[1:]).read_bytes(),'text/css' if path.endswith('.css') else 'application/javascript')
        if path in ('/faceport.ico','/favicon.ico'):
            icon=ROOT/'faceport.ico'
            if icon.is_file():return self.reply(icon.read_bytes(),'image/x-icon')
            return self.reply(b'',code=204)
        if path=='/config':
            return self.js(dict(game=config.read_text('utf-8-sig').strip() if config.exists() else '',
                                phGame=ph_library.default(),target=target_file.read_text('utf8') if target_file.is_file() else 'hs2',
                                last=projects.plan_path(engine.ROOT,'last').exists()))
        if path=='/progress':return self.reply(status)
        active=model
        if active:
            key='/'+active.key+'/'
            if path==key+'body':
                state=active.final
                stage=state['stage'] if state else getattr(active,'visible',None)
                if stage and (stage/'body.png').is_file():
                    return self.reply((stage/'body.png').read_bytes(),'image/png')
            if path in ('/ph'+key+'face','/ph'+key+'body','/ph'+key+'source'):
                state=getattr(active,'ph_state',None)
                if state:
                    name={'face':'face.png','body':'body.png','source':'hair.png'}[path.split('/')[-1]]
                    file=state['stage']/name
                    if file.is_file():return self.reply(file.read_bytes(),'image/png')
                return self.send_error(404)
            if path in (key+'body',key+'source'):
                name='display' if path.endswith('/source') and active.alpha else path.split('/')[-1]
                return self.reply((active.dir/(name+'.png')).read_bytes(),'image/png')
            if path==key+'bodyOcclusion' and game and active.final and active.final.get('materials'):
                # Same native detail and body UVs used to bake the head border.
                # Never expose arbitrary game paths on the preview server.
                from neckchannels import read_detail
                from PIL import Image
                from io import BytesIO
                data=BytesIO()
                Image.fromarray(read_detail(game)).save(data,format='PNG',compress_level=1)
                return self.reply(data.getvalue(),'image/png')
            if path in (key+'face',key+'normal',key+'occlusion'):
                state=active.final
                stage=state['stage'] if state else getattr(active,'visible',None)
                if stage:
                    f=stage/(path.split('/')[-1]+'.png')
                    if f.is_file():return self.reply(f.read_bytes(),'image/png')
        self.send_error(404)

    def do_POST(self):
        if self.headers.get('Host')!=host or self.headers.get('Origin')!=url or self.headers.get('X-FacePort')!='18':
            return self.send_error(403)
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<=size<160*1024**2:return self.send_error(413)
            raw=self.rfile.read(size)
            if not lock.acquire(False):return self.reply('后台任务正在运行，请稍后再试。',code=409)
            try:self.run_job(raw)
            finally:
                progress('')
                lock.release()
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as ex:
            traceback.print_exc()
            msg=str(ex) or '校验失败，请检查输入'
            if self.path=='/import' and not isinstance(ex,ValueError):msg='无法解析 GLB，请检查文件及内嵌材质。'+msg
            self.reply(msg,code=400)

    def run_job(self,raw):
        global game
        path=self.path
        if path=='/import':
            name=unquote(self.headers.get('X-Model-Name','head.glb'))
            return self.reply(use_model(raw,name))
        if path=='/pose':
            import inspect_pose
            opts=json.loads(raw)
            return self.reply(inspect_pose.packet(editor.checked(model,opts),opts.get('pose')),'application/octet-stream')
        if path=='/preview':
            return self.reply(packet(model,json.loads(raw)),'application/octet-stream')
        if path=='/browse':
            import subprocess
            if (ROOT/'FacePort.exe').is_file():
                result=subprocess.run([ROOT/'FacePort.exe','--browse-game'],stdin=subprocess.DEVNULL,
                    capture_output=True,encoding='utf8',check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                return self.reply(result.stdout.strip())
            import tkinter as tk
            from tkinter import filedialog
            win=tk.Tk();win.withdraw();win.attributes('-topmost',True)
            try:return self.reply(filedialog.askdirectory(parent=win,mustexist=True))
            finally:win.destroy()
        if path=='/diagnostics':
            import compat28
            return self.js(dict(version='M3.1',game='HS2',assets=compat28.LAST))
        if path=='/ph/diagnostics':
            return self.js(dict(version='M3.1',game='PlayHome',assets=ph_library.diagnostics()))
        if path=='/ph/check':
            progress('核验 PlayHome 64 位、IPA 和律子底卡')
            selected=ph_library.checked(raw.decode())
            ph_library.material_check(selected)
            if ph_library.default()!=str(selected):
                projects.put(ph_library.CFG,str(selected).encode())
            remember('ph')
            return self.reply(str(selected))
        if path=='/check':
            import compat28
            compat28.LAST.clear()
            game=None
            value=raw.decode().strip().strip('"')
            if len(value)<3 or value[1]!=':' or value[2] not in ('/','\\'):raise ValueError('请填写本机游戏根目录')
            checked=Path(value).resolve()
            progress('核验游戏资源')
            verify_game(checked)
            if not config.exists() or config.read_text('utf-8-sig').strip()!=str(checked):
                projects.put(config,str(checked).encode())
            game=checked
            remember('hs2')
            return self.reply(str(game))
        if path=='/open':
            dest=getattr(model,'last',lib.OUT)
            if not dest.is_dir():dest=lib.OUT
            dest.mkdir(exist_ok=True)
            os.startfile(dest)
            return self.reply(str(dest))
        o=json.loads(raw or b'{}')
        if path.startswith('/ph/'):
            method=path[4:]
            if method in ('preview','pose','generate'):
                import ph31_view as ph_view
                if method=='generate':
                    if str(ph_library.checked(o.get('checkedGame','')))!=ph_library.default():
                        raise ValueError('请先核验当前 PlayHome 目录。')
                    return self.js(ph_view.generate(model,o))
                data=ph_view.pose(model,o) if method=='pose' else ph_view.preview(model,o)
                return self.reply(data,'application/octet-stream')
            if method in ('list','launch','open','install','remove'):
                return self.js(ph_library.action(method,o))
            return self.send_error(404)
        if path=='/updates/check':
            import updates25
            return self.js(updates25.check())
        if path=='/updates/stage':
            import updates25
            return self.js(updates25.stage(o,progress))
        if path=='/plans':return self.js(projects.list_plans(engine.ROOT))
        if path=='/save':
            return self.reply(projects.save(engine.ROOT,model,o,editor.parameters(model,o)))
        if path=='/load':
            doc,glb=projects.read_plan(engine.ROOT,o['id'])
            return self.reply(use_model(glb,doc['file'],doc))
        if path=='/retire' and o.get('confirmed') is True:
            projects.retire(engine.ROOT,o['id'])
            return self.reply('已移到方案备份目录')
        if path=='/cache':
            return self.js(projects.cache(engine.ROOT,o.get('token') if o.get('confirmed') is True else None))
        if path=='/library':
            target=game if game and str(game)==o.get('checkedGame') else None
            return self.js(lib.manage(target,o,verify_game))
        if not game or str(game)!=o.get('checkedGame'):raise ValueError('请先核验当前游戏目录')
        if path=='/materials':
            state=editor.checked(model,o)
            progress('核验并计算遮蔽与法线贴图')
            verify_game(game)
            editor.materials(state,game)
            return self.reply(state['ticket'])
        if path=='/generate':return self.reply(generate(game,o,model))
        self.send_error(404)

def serve(cls=Handler,port=0,open_browser=True):
    global host,url
    server=ThreadingHTTPServer(('127.0.0.1',port),cls)
    host='127.0.0.1:'+str(server.server_port);url='http://'+host
    print(url,'关闭此窗口即可停止工作台',flush=True)
    projects.sweep(engine.ROOT)
    if open_browser:webbrowser.open(url)
    server.serve_forever()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-browser','--test',action='store_true')
    parser.add_argument('--port',default=0,type=int)
    args=parser.parse_args()
    serve(port=args.port,open_browser=not args.no_browser)

