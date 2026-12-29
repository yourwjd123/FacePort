"""HS2-only resource verification. An exact file or a proven compatible payload.
No overrides, no path cache. Re-evaluate the bytes actually passed to every consumer.
"""
import hashlib,io,json,struct
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from PIL import Image

PROFILES=Path(__file__).resolve().parent/'profiles28.py'
PRESET='custom/00/presets_f_00'
HEAD='chara/38/fo_head_38'
CARD='6222b7f303eb11ce6041b6428659ab34bfeba7366a3f5821369b535bb6b18e2a'
LISTS={'list/characustom/00':['ft_skin_b_00','so_hair_b_00','so_hair_f_00'],
       'list/characustom/30':['fo_head_30','ft_skin_f_30']}
LAST=[]
def digest(data):return hashlib.sha256(data).hexdigest()
def signature(value):
    return digest(json.dumps(value,sort_keys=True,separators=(',',':')).encode())
def check(condition,msg):
    if not condition:raise ValueError(msg)
@lru_cache(maxsize=1)
def profiles():
    from pins25 import PINS
    blob=PROFILES.read_bytes()
    check(digest(blob)==PINS['profiles28.py'],'兼容性基线损坏，请重新解压工作台。')
    from profiles28 import HS2_PROFILES
    return HS2_PROFILES
def card_parts(raw):
    import library
    prefix,h,b,face=library.validate(raw)
    with Image.open(io.BytesIO(raw),formats=('PNG',)) as pic:
        check(pic.width*pic.height<=25000000,'默认卡封面尺寸无效')
        pic.verify()
    i=8
    while i+12<=len(raw):
        n=int.from_bytes(raw[i:i+4],'big')
        tag=raw[i+4:i+8]
        i+=12+n
        if tag==b'IEND':break
    check(i<len(raw) and tag==b'IEND' and n==0,'默认卡封面截断')
    check(library.info(raw)['head']==2 and library.info(raw)['skin']==20,'默认卡头型或面部皮肤编号变化')
    # The thumbnail can differ. Every game block, version, face shape and
    # extension, including non-rendering parameters, remains byte exact.
    return dict(payload=digest(raw[i:]),blocks={k:digest(v) for k,v in b.items()})
def require_card(raw):
    if digest(raw)!=CARD:
        check(card_parts(raw)==profiles()[PRESET]['critical']['card'],'默认女性卡的结构、角色参数或扩展块与基线不一致')
def pick(e,name):
    values=[v for k,v in e.container.items() if k.endswith('/'+name+'.bytes')]
    check(len(values)==1 and values[0].type.name=='TextAsset','缺失或重复的条目 '+name)
    return values[0].read().m_Script.encode('utf8','surrogateescape')
def inspect(key,blob,baseline=None):
    import UnityPy
    check(blob.startswith(b'UnityFS\x00'),'UnityFS 文件头错误')
    e=UnityPy.load(blob)
    bundle=e.file;entries=list(bundle.files.items())
    check(len(entries) in (1,2) and hasattr(entries[0][1],'header'),'资源包布局不兼容')
    cab,f=entries[0];hd=f.header
    buf=f.reader.bytes
    check(hd.version==17 and hd.endian=='<' and hd.file_size==len(buf),'序列化格式、长度或字节序变化')
    check(len(entries)==1 or entries[1][0]==cab+'.resS','资源流引用不匹配')
    layout=dict(engine=f.unity_version,version=hd.version,platform=int(f.target_platform),format=bundle.version,
                tree=bool(f._enable_type_tree),files=[k for k,v in entries])
    payload=[digest(buf)]+[digest(v.bytes) for k,v in entries[1:]]
    result=dict(layout=layout,payload=payload)
    if baseline and layout==baseline['layout'] and payload==baseline['payload']:return result
    # With a changed container, only a closed set of pure data entries
    # may be considered independently. No new behaviour objects here.
    if key==PRESET or key in LISTS:
        check(all(o.type.name in ('AssetBundle','TextAsset') for o in e.objects),'预设或清单含非数据对象')
        if key==PRESET:
            raw=pick(e,'ill_default_female')
            if baseline is None:check(digest(raw)==CARD,'参考默认卡不一致')
            result['critical']=dict(card=card_parts(raw))
        else:
            result['critical']={k:digest(pick(e,k)) for k in LISTS[key]}
        return result
    # All copied assets are verified, not only the mesh used for fitting.
    # Compare complete serialized objects by class and path ID. A match
    # covers index order, vertex channels, UVs, bindposes, materials,
    # texture descriptors, renderer bones, script data and all PPtrs.
    groups=defaultdict(list)
    data=memoryview(buf)
    header=bytearray(buf[:hd.data_offset])
    spans=[]
    for pid,o in f.objects.items():
        lo=o.byte_start;hi=lo+o.byte_size
        check(hd.data_offset<=lo<=hi<=len(buf),'对象边界错误')
        spans.append((lo,hi))
        groups[o.type.name].append([pid,o.type_id,digest(data[lo:hi])])
        # The exporter's v17 offset-patch operation must be unambiguous.
        sig=struct.pack('<qII',pid,lo-hd.data_offset,o.byte_size)
        if key==HEAD:
            check(header.count(sig)==1,'头部对象表布局不兼容')
    spans.sort()
    check(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),'对象范围重叠')
    if key==HEAD:check(buf.count(b'chara/38/fo_head_38.unity3d')==2,'头部内置引用不兼容')
    # Compare the typed schema rather than string-table offsets and padding.
    # UnityPy can rewrite repeated type names using shared builtin strings.
    types=[]
    for typ in f.types:
        nodes=[] if typ.node is None else [[a.m_Type,a.m_Name,a.m_Level,a.m_Index,a.m_ByteSize,
            a.m_TypeFlags,a.m_Version,a.m_MetaFlag] for a in typ.node.traverse()]
        types.append([typ.class_id,typ.is_stripped_type,typ.script_type_index,
                      bytes(typ.old_type_hash or b'').hex(),bytes(typ.script_id or b'').hex(),nodes])
    schema=dict(types=types,external=[[bytes(x.guid or b'').hex(),x.type,x.path,x.temp_empty] for x in f.externals],
                scripts=[[x.local_identifier_in_file,x.local_serialized_file_index] for x in f.script_types],
                info=f.userInformation)
    result['critical']=dict(schema=signature(schema),streams=payload[1:],
                             objects={k:signature(sorted(v)) for k,v in groups.items()})
    return result
def classify(key,blob,base):
    if digest(blob)==base['sha256']:return 'exact'
    check(80<=len(blob)<=max(4*base['bytes'],4<<20),'资源文件长度异常')
    try:actual=inspect(key,blob,base)
    except ValueError:raise
    except Exception as exc:raise ValueError('无法解析 Unity 数据或条目 '+type(exc).__name__) from exc
    shape=actual['layout']
    if shape==base['layout'] and actual['payload']==base['payload']:return 'repacked'
    for k in shape:
        if k=='files' and (key==PRESET or key in LISTS):continue
        check(shape[k]==base['layout'][k],'资源布局不同 '+k)
    want,got=base['critical'],actual['critical']
    if want!=got:
        if key==PRESET:raise ValueError('默认女性卡数据、角色参数或扩展块不一致')
        if key in LISTS:raise ValueError('清单数据不同 '+','.join(k for k in want if got.get(k)!=want[k]))
        changes=[k for k in set(want['objects'])|set(got['objects']) if want['objects'].get(k)!=got['objects'].get(k)]
        if want['streams']!=got['streams']:changes.append('纹理或外部资源流')
        if want['schema']!=got['schema']:changes.append('对象表或类型结构')
        raise ValueError('关键对象不一致 '+'、'.join(sorted(changes))[:160])
    return 'compatible'
def require_bundle(key,data):
    try:return classify(key,data,profiles()[key])
    except ValueError as exc:raise ValueError(key+' · '+str(exc)) from exc
def verify(game):
    current=[];fail=[]
    for key,base in profiles().items():
        row=dict(asset=key,expected=base['sha256'])
        try:
            b=(game/'abdata'/(key+'.unity3d')).read_bytes()
            row.update(sha256=digest(b),bytes=len(b))
            row['status']='exact' if row['sha256']==row['expected'] else classify(key,b,base)
            del b
        except (OSError,ValueError) as exc:
            reason=('找不到文件' if isinstance(exc,FileNotFoundError) else '无法读取文件') if isinstance(exc,OSError) else str(exc)
            row.update(status='rejected',reason=reason)
            fail.append(key+' · '+reason)
        current.append(row)
    LAST[:]=current
    if fail:raise ValueError('资源核验失败 '+fail[0]+(' 等 %d 项'%len(fail) if len(fail)>1 else '')+'。可导出诊断。')
    return current
