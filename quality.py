"""Physical seam checks. Shared vertices at UV splits are tested in object space."""
from pathlib import Path
import json, numpy as np
from neck_intersections import inspect, edge_hits
from neck_angles import analyze
from sleeve import turn,weld,radius
from throat import sections,check_final
from geometry import require

def verify(dev,rest,trace=None):
    path=dev/'A.npz'
    m=dict(np.load(path));p=m['p'];t=m['t']
    vm=dict(np.load(dev/'vertex_map.npz'));begin=int(np.flatnonzero(vm['origin']>=2)[0])
    actual=p[:begin]
    source=actual-vm['delta'][:begin]
    faces=t[(t<begin).all(1)]
    a=turn(rest[:begin,:3],faces);b=turn(actual,faces);c=turn(source,faces)
    changed=np.flatnonzero(((a*b).sum(1)<=0)&(np.linalg.norm(a,axis=1)>1e-13))
    inherited=[];introduced=[]
    metrics=analyze(path);cross=inspect(path)
    # Independently measure the saved surface, including the nape completion.
    ind,ix=weld(p)
    metrics['throat']=sections(p[ind],ix[t],ix[m['ring']],radius())
    for pair in cross['pairs']:
        i,j=pair['faces']
        if pair['kind']=='source_source' and max(t[i].max(),t[j].max())<begin:
            x,y=source[t[[i]]],source[t[[j]]]
            if len(edge_hits(x,y)[0])+len(edge_hits(y,x)[0]):
                inherited.append([i,j]);continue
        introduced.append(pair)
    summary=dict(geometry=metrics,contacts=cross,sourcePairs=inherited,additionalPairs=int(len(introduced)),
        turnsVsInitial=changed.tolist(),wrongSourceOrientation=changed[(b[changed]*c[changed]).sum(1)<=0].tolist())
    issue='新增相交仍未消除，请查看颈部诊断。'
    if trace is not None:
        from diagnostic20 import summarize
        trace['diagnostics']=summarize(m,trace,summary,introduced)
        summary['diagnostics']=trace['diagnostics']
        summary['attachment']=trace.get('attachment')
        issue=trace['diagnostics']['message']
    (dev/'quality.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=lambda x:x.tolist()),'utf8')
    require(not introduced,issue)
    if trace is not None:
        require(not trace['diagnostics']['afterFold'],issue)
    require(not summary['wrongSourceOrientation'],'颈部存在未消除的局部反折，请校正裁切位置和颈长。')
    require(metrics['upper']['matched']==metrics['upper']['expected'],'颈部选区有开口，请将裁切线移至完整皮肤截面或检查头发遮挡。')
    require(metrics['lower']['matched']==metrics['lower']['expected'] and not metrics['opposing_band_faces'],'颈部有折叠或接口不完整，请调整高度。')
    require(metrics['skin_patch']['all']['opposing']==0,'裁切边沿的面片方向异常，请调整裁切线。')
    check_final(metrics['throat'],radius())
    return summary

