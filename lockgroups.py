"""Recover small, disconnected long-hair islands excluded by the colour mask."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from importer import sample


def refine(A, f, T, mask, kind):
    """Only called for inferred masks. Explicit material tags take priority."""
    if kind == 'bald' or not mask.any() or mask.all():
        return mask
    from geometry import R, angle, around
    source = np.flatnonzero(~mask)
    faces = f[source]
    # Weld UV copies only for establishing skin connectivity. An island still
    # attached to the main skin at a single welded vertex is protected.
    nodes, local = np.unique(faces, return_inverse=True)
    _, welded = np.unique(A[nodes,:3].round(6), axis=0, return_inverse=True)
    t = welded.ravel()[local.reshape(-1,3)]
    i, j = t.ravel(), np.roll(t, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(i)),(i,j)),shape=(welded.max()+1,)*2)
    labels = connected_components(graph,directed=False)[1][t[:,0]]
    sizes = np.bincount(labels)
    # Select the native neck neighbourhood in body-relative units. The
    # posterior and side surfaces can carry locks. Keep the anterior jaw out.
    radius = np.median(np.hypot(R[:,0],R[:,2]+.045))
    h = A[:,1]-around(R,angle(A),R)[:,1]
    rho = np.hypot(A[:,0],A[:,2]+.045)
    near = (abs(h)<.65*radius) & (rho<1.55*radius) & (A[:,2]<.6*R[:,2].max())
    hair = f[mask]
    shared = np.zeros(len(A),bool)
    shared[hair] = True
    check = (sizes[labels] < .025*sizes.max()) & (near[faces] & shared[faces]).any(1)
    if not check.any():
        return mask
    # Require a real shared GLB edge, not mere spatial proximity of a loose
    # earring, collar or clothing island. Use local neighbouring hair colours.
    row = hair.ravel()
    incidence = coo_matrix((np.ones(len(row)),(row,np.repeat(np.arange(len(hair)),3))),
                           shape=(len(A),len(hair))).tocsr()
    fixed = mask.copy()
    for key in np.unique(labels[check]):
        ids = np.flatnonzero(labels == key)
        part = faces[ids]
        neighbours = hair[np.unique(incidence[np.unique(part)].indices)]
        border = set(map(tuple,np.sort(np.c_[part.ravel(),np.roll(part,1,axis=1).ravel()],axis=1)))
        if not any(tuple(edge) in border for edge in np.sort(
                np.c_[neighbours.ravel(),np.roll(neighbours,1,axis=1).ravel()],axis=1)):
            continue
        colour = np.median(sample(T,A[part,6:8].mean(1)),axis=0)
        adjacent = sample(T,A[neighbours,6:8].mean(1))
        if colour.max() < .35*255 and np.median(np.linalg.norm(adjacent-colour,axis=1)) < .10*255:
            fixed[source[ids]] = True
    return fixed
