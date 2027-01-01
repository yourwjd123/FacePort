"""The UI initiates both calls. Never accept a download address from a client."""
import json, os, re, secrets, subprocess, time, uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler

ROOT=Path(__file__).resolve().parent
REPO='yourwjd123/FacePort'
API='https://api.github.com/repos/'+REPO+'/releases?per_page=30'
MAX=48*1024*1024
_offer=None

def version(text):
    if not isinstance(text,str) or not re.fullmatch(r'(?:0|[1-9]\d{0,3})(?:\.(?:0|[1-9]\d{0,3})){2}',text,re.ASCII):
        raise ValueError('版本格式有误。')
    return tuple(map(int,text.split('.')))

def trusted(url):
    u=urlsplit(url)
    if u.scheme!='https' or u.netloc not in ('api.github.com','github.com','release-assets.githubusercontent.com','objects.githubusercontent.com'):
        raise ValueError('更新地址不受信任。')

class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        trusted(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def fetch(url,limit):
    trusted(url)
    request=Request(url,headers={'User-Agent':'FacePort-Windows-x64','Accept':'application/vnd.github+json' if url==API else 'application/octet-stream'})
    try:
        with build_opener(Redirect()).open(request,timeout=20) as r:
            if r.status!=200:raise ValueError('更新服务响应异常。')
            data=r.read(limit+1)
            if len(data)>limit:raise ValueError('更新下载超过大小限制。')
            return data
    except HTTPError as e:
        if e.code==404 and url==API:raise FileNotFoundError from None
        raise ValueError('更新服务暂不可用，HTTP '+str(e.code)+'。请稍后重试。') from None
    except (URLError,OSError) as e:
        raise ValueError('连接 GitHub 失败，请检查网络后重试。当前版本可继续使用。') from e

def stable_release(records):
    # Older installations depend on GitHub's /latest pointing at their last
    # compatible signed release. This channel has its own trust root.
    if not isinstance(records,list):
        raise ValueError('更新源未返回发行列表。')
    candidates=[]
    for record in records:
        if not isinstance(record,dict) or record.get('draft') is not False or record.get('prerelease') is not False:
            continue
        tag=record.get('tag_name')
        if not isinstance(tag,str) or not tag.startswith('v'):
            continue
        try: code=version(tag[1:])
        except ValueError: continue
        if code>=(4,0,0):
            candidates.append((code,record))
    return max(candidates,key=lambda x:x[0])[1] if candidates else None

def check():
    global _offer
    _offer=None
    current=(ROOT/'setup/version.txt').read_text('ascii').strip()
    result=dict(current=current)
    if (ROOT/'.faceport-update/pending').exists():
        return dict(result,message='更新已准备好，请保存方案并从通知区退出，再次启动后安装。')
    try: info=stable_release(json.loads(fetch(API,4*1024**2)))
    except FileNotFoundError:
        return dict(result,message='暂未找到公开仓库或正式版本。当前版本可继续使用。')
    except (ValueError,TypeError) as e:
        if isinstance(e,json.JSONDecodeError):raise ValueError('无法读取更新信息。') from e
        raise
    if info is None:
        return dict(result,message='暂未找到 M4.0 及以上的正式版。当前版本可继续使用。')
    tag=info.get('tag_name')
    if not isinstance(tag,str) or not tag.startswith('v'):raise ValueError('更新标签格式有误。')
    ver=tag[1:]
    if version(ver)<=version(current):return dict(result,message='已是最新正式版。')
    filename='FacePort-'+ver+'-win-x64.zip'
    items=[]
    for name,limit in ((filename,MAX),(filename+'.sig',384)):
        source='https://github.com/'+REPO+'/releases/download/'+tag+'/'+name
        matches=[a for a in info.get('assets',[]) if a.get('name')==name and a.get('browser_download_url')==source and a.get('state')=='uploaded']
        if len(matches)!=1 or type(matches[0].get('size'))!=int or not 0<matches[0]['size']<=limit:
            raise ValueError('缺少完整的 Windows x64 轻量包或签名，已保留当前版本。')
        items.append((source,matches[0]['size']))
    token=secrets.token_hex(20)
    _offer=(token,time.monotonic()+900,ver,items)
    return dict(result,message='发现正式版 '+ver+'。',size=items[0][1],version=ver,token=token)

def stage(o,progress):
    global _offer
    if not _offer or o.get('confirmed') is not True or o.get('token')!=_offer[0] or time.monotonic()>_offer[1]:
        raise ValueError('本次确认已过期，请重新检查更新。')
    _,_,ver,items=_offer
    updates=ROOT/'.faceport-update'
    updates.mkdir(exist_ok=True)
    if updates.resolve()!=updates or updates.is_junction() or updates.is_symlink():
        raise ValueError('更新目录异常。')
    pending=updates/'pending'
    if pending.exists():raise ValueError('已有待安装版本，请重启工作台。')
    folder=updates/uuid.uuid4().hex
    folder.mkdir()
    paths=[folder/'package.zip',folder/'package.sig',folder/'version.txt']
    try:
        for path,(source,length) in zip(paths,items):
            progress('下载 Windows x64 更新包和签名')
            data=fetch(source,length)
            if len(data)!=length:raise ValueError('下载不完整，请重新尝试。')
            with path.open('xb') as f:f.write(data)
        progress('验证更新签名和包内版本')
        with paths[2].open('xb') as f:f.write(ver.encode('ascii'))
        p=subprocess.run([ROOT/'FacePort.exe','--verify-update',folder.name,ver],
             stdin=subprocess.DEVNULL,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=90)
        if p.returncode:raise ValueError('签名、版本或文件校验未通过。当前安装未更改。')
        folder.rename(pending)
        _offer=None
    finally:
        if folder.exists() and folder.resolve()==folder:
            for p in paths:p.unlink(missing_ok=True)
            folder.rmdir()
    return dict(message='签名已验证。请先保存方案，从通知区退出，再双击 FacePort.exe 安装 '+ver+'。')
