"""Measure the source before clipping. Only a similarity is applied to the entire GLB."""
from functools import lru_cache
import numpy as np
from geometry import require
from anchor22 import _measure, _sample
from fit4 import radius

def planes(p,f,tip,drop,rgb=None):
    """Sample actual cheek planes at fixed fractions of the nose/chin distance.
    Reject peripheral sheets. Each slice votes once regardless of tessellation.
    """
    x,y,z=((p-tip)/drop).T
    skin=None
    if rgb is not None:
        core=(abs(x)<.54)&(abs(y)<.27)&(z>-.4)
        if core.sum()>=8:
            skin=np.median(rgb[core],0)
    out=[]
    for h in (-.22,0.,.18,.32):
        hit=(y>h)[f]
        t=f[hit.any(1)&~hit.all(1)]
        i,j=t.ravel(),np.roll(t,1,axis=1).ravel()
        k=(y[i]>h)!=(y[j]>h)
        i,j=i[k],j[k]
        a=(h-y[i])/(y[j]-y[i])
        u=x[i]+a*(x[j]-x[i]);v=z[i]+a*(z[j]-z[i])
        good=(abs(u)<1.42)&(v>-.91)&(v<.08)
        if skin is not None:
            c=rgb[i]+a[:,None]*(rgb[j]-rgb[i])
            good &= (c.mean(1)>.56*skin.mean())&(c.mean(1)<max(1.8*skin.mean(),128.))
        half=[]
        for side in (-1,1):
            q=side*u[good&(side*u>0)]
            if len(q)>3:half.append(float(np.quantile(q,.965)))
        if len(half)==2 and min(half)>.46 and max(half)<1.55*min(half):
            out.append(sum(half)*drop)
        else:out.append(None)
    return out,skin

def profile(p,f,rgb=None):
    rb=radius()
    tip,w=_measure(p,f,rb)
    jaw=float(np.median(_sample(p,f,tip,rb)))
    d=float(tip[1]-jaw)
    widths,tone=planes(p,f,tip,d,rgb)
    x,y,z=((p-tip)/d).T
    # Require an upper surface extending across the head. A thin hairpin
    # cannot supply a crown. Compare colour with the same mesh's skin.
    q=(abs(x)<.79)&(y>1.19)&(z<-.26)&(z>-3.)
    tops=[]; agreement=[]
    if q.sum()>15:
        for u in np.linspace(-.56,.56,5):
            ids=q&(abs(x-u)<.17)
            if ids.sum()<4:continue
            top=np.quantile(y[ids],.993)
            tips=ids&(y>top-.14)
            tops.append(float(d*(1+top)))
            if tone is not None:
                c=np.median(rgb[tips],0)
                agreement.append(np.linalg.norm(c-tone)/max(np.linalg.norm(tone),50.))
    crown=None
    if len(tops)>=4 and np.ptp(tops)<.46*d and (not agreement or np.quantile(agreement,.75)<.26):
        crown=float(np.median(tops))
    return dict(nose=tip.tolist(),noseChin=d,jaw=jaw,cheek=w,sections=widths,crown=crown)

@lru_cache(maxsize=1)
def reference():
    from miwa24 import head,metrics
    a=head()
    ref=profile(a['p'],a['t'])
    ref['metrics']=metrics()
    return ref

def scale(src,ref):
    widths=[a/b for a,b in zip(src['sections'],ref['sections']) if a and b]
    face=src['noseChin']/ref['noseChin']
    cheek=src['cheek']/ref['cheek']
    width=float(np.median(widths)) if len(widths)>=2 else cheek
    # Reliability weighting in log space. Do not count the same width
    # repeatedly. Reject an inconsistent crown rather than measuring a hat.
    values=[face,cheek,width]
    middle=np.median(values)
    trusted=src['crown'] and ref['crown'] and abs(np.log(src['crown']/ref['crown']/middle))<.21
    weights=np.array([.40,.30,.30])
    if trusted:
        values.append(src['crown']/ref['crown'])
        weights=np.r_[.30*weights,.70]
    ratios=np.asarray(values)
    spread=float(np.ptp(np.log(ratios)))
    factor=float(np.exp(-weights@np.log(ratios.clip(middle*.83,middle*1.17))))
    require(.72<factor<1.42 and spread<.50,
            '头部各截面尺寸差异过大，请在校正朝向、大小与位置中核对比例。')
    return factor,dict(crownUsed=bool(trusted),noseChinRatio=face,cheekRatio=cheek,
                     sectionsRatio=width,spread=spread,scale=factor)

def throat_depth(p,f,jaw):
    # Estimate throat recession only where the centre and both sides of
    # several slices have support below the jaw. Clothes don't determine size.
    rb=radius()
    x,y,z=p.T
    rows=f[(abs(x[f])<.65*rb).any(1)&(y[f].min(1)<jaw)&(y[f].max(1)>jaw-.51*rb)]
    votes=[]
    for h in jaw-rb*np.linspace(.10,.47,5):
        hit=(y>h)[rows]
        t=rows[hit.any(1)&~hit.all(1)]
        i,j=t.ravel(),np.roll(t,1,axis=1).ravel()
        k=(y[i]>h)!=(y[j]>h)
        i,j=i[k],j[k]
        a=p[i]+(p[j]-p[i])*((h-y[i])/(y[j]-y[i]))[:,None]
        q=a[abs(a[:,0])<.4*rb]
        if len(q)>=4 and q[:,0].min()<-.09*rb and q[:,0].max()>.09*rb:
            votes.append(float(np.quantile(q[:,2],.98)))
    if len(votes)<3 or np.ptp(votes)>.41*rb:return None
    return float(np.median(votes))

def depth_support(p,f,ref):
    from miwa24 import body
    from geometry import smooth
    rb=radius()
    z=throat_depth(p,f,ref['jaw'])
    if z is None:return 0.
    b,t,*_=body()
    target=throat_depth(b,t,ref['jaw'])
    if target is None:return 0.
    lack=(target-z)/rb
    # A missing neck or a very distant surface must not translate the face.
    if not (.25<lack<.72):return 0.
    return float(rb*min(.43,.84*lack)*smooth((lack-.25)/.12)*smooth((.72-lack)/.11))

def register(A,f,rgb):
    ref=reference()
    src=profile(A[:,:3],f,rgb)
    factor,diag=scale(src,ref)
    nose=np.array(src['nose'])
    # The detector's image box supplies orientation and a rough search range.
    # Preserve the existing cut editor's working height. Depth is calibrated
    # before clipping, so both complete and missing necks get the same pose.
    target=np.array(ref['nose'])
    target[1]=ref['jaw']+factor*src['noseChin']
    out=A.copy()
    out[:,:3]=(A[:,:3]-nose)*factor+target
    dz=depth_support(out[:,:3],f,ref)
    out[:,2]+=dz
    target[2]+=dz
    diag.update(throatDepthShift=dz,source=src,translation=(target-factor*nose).tolist(),
                calibration='miwa24',predictedCheek=diag['cheekRatio']*factor,
                predictedHeight=src['crown']*factor if diag['crownUsed'] else None)
    return out,diag

def seat(p,skin,tip,width,ref_width,jaw,trim):
    ref=reference()
    fixed=ref['metrics']
    gap=float(fixed['gap'])
    h=float(fixed['headHeight'])
    base=float(fixed['shoulderY'])
    wanted=gap*(1.+trim)
    return dict(shoulderY=base,nativeGap=gap,nativeHead=h,nativeRatio=gap/h,
                scale=1.,targetGap=wanted,targetChin=base+wanted,trim=trim,
                target='miwa24',widthRatio=width/ref['cheek'],shoulderWidth=fixed['shoulderWidth'],
                faceToShoulder=width/fixed['shoulderWidth'],referenceFaceToShoulder=ref['cheek']/fixed['shoulderWidth'])

def compare(model,source,faces,opts,fit,p,t,band,shading):
    """Always measure the result. No generated neck, D5 eye or mouth vertices
    provide registration. Measurements are never fed back as local face warps.
    """
    ref=reference()
    target=ref['metrics']
    src=model.info.get('registration24',{})
    n=int(np.flatnonzero(band)[0])
    tri=t[(t<n).all(1)]
    data=dict(version=24,target=target,importRegistration=src,
              mode=opts['kind'],drive=opts['drive'] or 'static',
              manualScale=opts['scale'],manualHeight=fit.get('manual',False),
              colour=dict(direction='source_to_body',body=shading['body_rgb'],
                          samples=model.info.get('sourceTone'),protectedEdits=shading['protected_edits']))
    try:
        m=profile(p[:n,:3],tri)
        h=target['headHeight']
        jaw=m['jaw']
        width=target['shoulderWidth']
        sections=[a/b for a,b in zip(m['sections'],ref['sections']) if a and b]
        metrics=dict(jawY=jaw,frontGap=jaw-target['shoulderY'],
                     frontGapRatio=(jaw-target['shoulderY'])/target['gap'],
                     cheekShoulderRatio=m['cheek']/width,cheekRatio=m['cheek']/ref['cheek'],
                     sectionRatio=float(np.median(sections)) if sections else None,
                     noseChinRatio=m['noseChin']/ref['noseChin'],depth=m['nose'][2]-ref['nose'][2])
        if opts['kind']=='bald' and m['crown'] and src.get('crownUsed'):
            metrics.update(headHeight=m['crown'],heightRatio=m['crown']/ref['crown'],
                           headShoulderRatio=m['crown']/width)
        # Check oblique cuts through the jaw on both sides at face-relative
        # offsets. These do not control scaling when hair hides the surface.
        from anchor22 import _profile
        from miwa24 import head
        native=head()
        def flanks(v,f,obs):
            nose=np.array(obs['nose']);d=obs['noseChin']
            rows=f[(v[f,2].max(1)>nose[2]-.85*d)]
            q=[]
            for side,left in zip((-1,1),('shoulderLeftY','shoulderRightY')):
                heights=[_profile(v,rows,nose[0]+side*dx*obs['cheek'],nose[2]-.86*d,nose[1],d*.73)
                         for dx in (.30,.34,.38,.42)]
                good=[a for a in heights if a is not None]
                q.append(float(np.median(good))-target[left] if good else None)
            return q
        metrics.update(sideGaps=flanks(p[:n,:3],tri,m),
                       referenceSideGaps=flanks(native['p'],native['t'],ref))
        data.update(measured=metrics,status='measured')
    except ValueError as err:
        # Preserve the manual path for a scan with insufficient skin.
        data.update(status='manual_review',reason=str(err))
    return data
