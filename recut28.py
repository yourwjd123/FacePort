"""Bounded recovery only after a failed neck check. No quality guard exceptions."""
import numpy as np
import capture
from geometry import angle

def candidates(A,f,o,meta):
    reason=meta['issue'] or meta['error']
    if (not reason or 'd5' in meta or '发束' in reason and '颈' not in reason or
        not any(k in reason for k in ('自交','原生身体','过渡带','补片','折返','反折','方向异常','上沿','接合','颈部有折叠','前颈边界','截面前沿'))):
        return
    diag=meta.get('diagnostics',{})
    level=np.array(meta['levels']);slope=float(meta['slope'])
    proposed=capture.propose(A,f,o)
    goal=np.array(proposed['levels']);rise=proposed['slope']
    rad=capture.RAD
    points=np.asarray(diag.get('points',[]))
    if len(points):
        points=points-np.array(meta.get('fitTranslation',[0.,0.,0.]))
        theta=np.arange(12)*np.pi/6
        near=np.max(np.cos(theta[:,None]-angle(points)),axis=1)
        # Lift around affected sectors only. Preserve the unaffected handles.
        amount=np.exp((near-1)/.145)
        target=level+np.minimum(.215*rad,np.maximum(.085*rad,goal-level))*amount
        if np.max(abs(goal-level))<.95*rad:
            yield 'local',target.tolist(),slope
    if np.max(abs(goal-level))>.95*rad:
        # On a severely low cut the collar/body are already inside the head.
        # Re-evaluate a measured neck section, preserving local edits.
        target=goal+.4*(level-level.mean())
        yield 'section',target.tolist(),rise
    else:
        if np.max(abs(goal-level))<.015*rad and abs(slope-rise)<.01:
            goal=level+.14*rad
        yield 'section',(goal+.55*(level-level.mean())).tolist(),rise
