"""Sample visible albedo, including tiny submeshes painted by hand."""
from pathlib import Path
from source import source
import cv2
import numpy as np
from PIL import Image

def lookup(texture,u):
    samples=[]
    for start in range(0,len(u),16000):
        pts=(u[None,start:start+16000]*len(texture)-.5).astype('f')
        samples.append(cv2.remap(texture,pts,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0])
    return np.concatenate(samples,axis=0)

# Use the approved pre-completion palette. The complete lock geometry is
# still used by the hair shader, grain, tangents, opacity and bone weights.
reference=Path('dev/hair_reference26.npy')
if reference.is_file():
    centers=np.load(reference,allow_pickle=False)
    assert centers.ndim==2 and centers.shape[1]==2 and len(centers)>0 and np.isfinite(centers).all()
else:
    with np.load('dev/locks.npz') as data:
        centers=data['arr_2'][data['arr_1']].mean(1)
colors=lookup(source()[3],centers)
alpha=Path('dev/alpha.png')
if alpha.exists():
    with Image.open(alpha) as image:
        visible=lookup(np.asarray(image),centers)>=32
    if visible.any():colors=colors[visible]
tint=(np.percentile(colors,70,axis=0)/255.).tolist()

