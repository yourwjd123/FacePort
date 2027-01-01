"""The verified game prefab's native indices. No source-mesh indices live here."""
import numpy as np

NAMES = tuple('head.' + name for name in """
e00_defo e01_close e02_close_R e03_close_L e04_warai e04_warai_cl
e05_damage e06_damage_R e07_damage_L e08_odoroki e09_wink_R e10_wink_L
e11_wink_cl e12_wink_half e13_ikari e14_ikari_cl
g01_warai1 g02_warai2 g03_ikari1 g04_ikari2 g05_kanasimi1 g06_kanasimi2
g07_damage g08_up g09_up_R g10_up_L
k01_warai1 k01_warai1_op k02_warai2 k02_warai2_op k03_kanasimi k03_kanasimi_op
k04_ikari k04_ikari_op k05_fukure k05_fukure_op k06_damage k06_damage_op
k07_rightup k07_rightup_op k08_leftup k08_leftup_op
k09_open1 k10_open2 k11_kiss k11_kiss_op k12_fera k13_sitadasi1 k14_sitadasi2
k15_sitadasi3 k16_ahe1 k17_ahe2 k18_a k19_i k20_u k21_e k22_o k23_tehepero
""".split())

# Endpoints in FaceBlendShape.PtnSet are (Close, Open), zero based.
EYES = ((1, 0), (5, 4), (12, 13), (12, 13), (15, 14), (12, 13), (12, 13),
        (6, 6), (6, 7), (6, 8), (12, 13), (1, 9), (1, 2), (1, 3), (12, 10), (12, 11))
BROWS = tuple((j, j) for j in (0, 16, 17, 18, 19, 20, 21, 22, 20, 20, 20, 23, 0, 0, 25, 24))
MOUTH = ((0, 42), (26, 27), (28, 29), (30, 31), (32, 33), (34, 35), (36, 37),
         (38, 42), (40, 42), (57, 57), (42, 42), (43, 43), (44, 45), (46, 46),
         (47, 47), (48, 48), (49, 49), (50, 50), (51, 51), (52, 52), (53, 53),
         (54, 54), (55, 55), (56, 56), (26, 29), (32, 37))
ROUTES = dict(EyesCtrl=EYES, EyebrowCtrl=BROWS, MouthCtrl=MOUTH)
ACTIVE = (*range(1, 39), 40, *range(42, 46), *range(52, 57))
assert len(NAMES) == 58 and len(ACTIVE) == 48
assert set(ACTIVE) <= {i for pairs in ROUTES.values() for pair in pairs for i in pair}


def check_channels(shapes):
    assert len(shapes.channels) == len(shapes.shapes) == len(shapes.fullWeights) == len(NAMES)
    assert all(c.name == NAMES[j] and c.frameIndex == j and c.frameCount == 1
               for j, c in enumerate(shapes.channels))
    assert all(w == 100 for w in shapes.fullWeights)
    return [(c.name, c.nameHash, c.frameIndex, c.frameCount) for c in shapes.channels]


def controller(env):
    """Follow the private prefab's controller -> target -> renderer -> mesh."""
    root, = [o for o in env.objects if o.type.name == 'GameObject'
             and o.read().m_Name == 'p_cf_head_02']
    objects = root.assets_file.objects

    def components(obj, kind):
        return [objects[c.component.path_id] for c in obj.read().m_Component
                if objects[c.component.path_id].type.name == kind]

    ctrl, = [o for o in components(root, 'MonoBehaviour')
             if o.read().m_Script.read().m_ClassName == 'FaceBlendShape']
    tree = ctrl.read_typetree()
    assert tree['m_Enabled'] and tree['m_GameObject']['m_PathID'] == root.path_id
    assert tree['EyebrowCtrl']['SyncBlink'] == 1
    brow, = tree['EyebrowCtrl']['FBSTarget']
    ptr = brow['ObjTarget']
    head = objects[ptr['m_PathID']]
    assert ptr['m_FileID'] == 0 and head.read().m_Name == 'o_head'
    for name, pairs in ROUTES.items():
        target, = [t for t in tree[name]['FBSTarget'] if t['ObjTarget'] == ptr]
        assert tuple((v['Close'], v['Open']) for v in target['PtnSet']) == pairs, name
    renderer, = components(head, 'SkinnedMeshRenderer')
    r = renderer.read()
    assert r.m_GameObject.path_id == head.path_id and r.m_Enabled
    assert len(r.m_BlendShapeWeights) == 58 and not any(r.m_BlendShapeWeights)
    assert len(r.m_Bones) == 43 and r.m_Bones[30].read().m_GameObject.read().m_Name == 'cf_J_FaceRoot_s'
    assert r.m_Mesh.file_id == 0
    blink, eyes = tree['BlinkCtrl'], tree['EyesCtrl']
    assert blink['BlinkFrequency'] == 30 and np.isclose(blink['BaseSpeed'], .15)
    assert np.allclose([eyes[k] for k in ('OpenMin', 'OpenMax', 'FixedRate')], [0., .9, -.1])
    info = dict(presets=ROUTES, blink=blink, eyes={k: eyes[k] for k in ('OpenMin', 'OpenMax', 'FixedRate')})
    return objects[r.m_Mesh.path_id], info
