"""Explain the same contacts as the export gate, with positions in preview space."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from neck20 import folded

def summarize(m,tr,report,extra):
    p,f=m['p'],m['t']
    first=int(tr['native']['firstFace'])
    start=tr.get('rear_patch',{}).get('firstFace',len(f))
    k=tr['native']['target'][0]
    diag=dict(tr['solve20'])
    def name(i):
        return '保留网格' if i<first else ('后颈补片' if i>=start else '过渡带')
    groups=Counter()
    source=[]
    for row in extra:
        i,j=row['faces']
        a,b=name(i),('原生身体' if row['kind'].endswith('_body') else name(j))
        groups[a+'与'+b if a!=b else a+'自交']+=1
        if i<first and (b=='原生身体' or j<first):
            source.append(row['xyz'])
    # The independent preflight covers the generated band and free rear cap.
    # Source-only conflicts are invariant when no support trial ran.
    if not diag['support']:
        diag['before']+=len(source)
        diag['beforePoints']=(diag['beforePoints']+source)[:512]
    bad=folded(np.c_[p,m['n']],f,np.arange(first,len(f)))
    wrong=np.array(report['wrongSourceOrientation'],dtype=int)
    points=[row['xyz'] for row in extra]+p[f[np.r_[bad,wrong]],:3].mean(1).tolist()
    geo=report['geometry']
    # Preserve the real open arc. The inferred gap must not be drawn as a skin seam.
    count=len(tr['line'])
    upper=p[k-count-tr['missing']:k-tr['missing']]
    edges=np.stack((upper,np.roll(upper,-1,axis=0)),axis=1)
    if tr['missing']:edges=edges[:-1]
    if geo['upper']['expected']!=geo['upper']['matched']:
        # Accept only real common edges, including coincident UV chart copies.
        d,ids=cKDTree(upper).query(p)
        ids[d>1.e-6]=-1
        def keys(faces):
            a=ids[faces].ravel()
            b=np.roll(ids[faces],1,axis=1).ravel()
            keep=(a>=0)&(b>=0)&(a!=b)
            return Counter(map(tuple,np.sort(np.c_[a[keep],b[keep]],axis=1)))
        source_keys=keys(f[:first]); band_keys=keys(f[first:start])
        pairs=[tuple(sorted((i,(i+1)%count))) for i in range(len(edges))]
        ok=np.asarray([source_keys[t]==band_keys[t]==1 for t in pairs])
        points+=edges[~ok].mean(1).tolist()
        edges=edges[ok]
    if extra:
        what='、'.join(f'{k} {n} 对' for k,n in groups.most_common(3))
        tip='请定位红点，点选主皮肤或微调相邻裁线。'
        if any('过渡带' in k and '原生身体' in k for k in groups):
            tip='请在红点方向上调裁线或恢复自动颈长，再核对侧面。'
        elif any('原生身体' in k for k in groups):
            tip='请定位红点，检查衣领和低垂附件的保留范围。'
        message=what+'。'+tip
    elif len(bad) or len(wrong):
        message='后颈补片' if np.any(bad>=start) else ('过渡带' if len(bad) else '保留区')
        message+='仍有方向异常，请定位红点并微调对应裁线。'
    elif geo['upper']['expected']!=geo['upper']['matched']:
        message='上沿有未接合边，请选择主皮肤所在片层。'
    else:
        changes=[]
        if diag['support']:changes.append('前颈支撑')
        if diag['rear']:changes.append('后颈避让')
        if diag.get('rerouted'):changes.append('过渡带重建')
        message=('已完成'+'和'.join(changes)+'。' if changes else '')+'未发现新增穿插。'
        if report['sourcePairs']:message+='保留了源模原有的相交。'
    diag.update(after=len(extra),afterFold=len(bad)+len(wrong),points=points[:512],
                edges=edges.tolist(),message=message,groups=dict(groups))
    return diag
