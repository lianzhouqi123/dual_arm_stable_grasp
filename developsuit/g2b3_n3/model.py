"""Exact named collision edit, compiled-model parity, native contact taxonomy."""
import csv
import re
import xml.etree.ElementTree as ET

from developsuit.g1_n3.scene import names, jacobian
from developsuit.g1_n3.audit import descendants, dense_constraint_jacobian
from developsuit.g2b_n3.primary import blocks
from .common import *

STEMS = ('base_gripper_left', 'Left_1_Link_gripper_left', 'Left_Support_Link_gripper_left',
         'Left_2_Link_gripper_left', 'Right_1_Link_gripper_left',
         'Right_Support_Link_gripper_left', 'Right_2_Link_gripper_left')
CATEGORIES = ('base_ground', 'other_link_environment', 'gripper_payload',
              'gripper_other_robot', 'other_link_payload', 'payload_environment', 'other')


def targets():
    return [f'{stem}_cnt{suffix}' for suffix in ('','_2','_3') for stem in STEMS]


def generate():
    source = ORIGINAL_XML.read_text()
    root = ET.fromstring(source)
    geoms = {e.get('name'):e for e in root.findall('.//worldbody//geom')}
    assert len(targets()) == 21 and all(n in geoms for n in targets())
    for name in targets():
        pattern = r'<geom\b[^>]*\bname="' + re.escape(name) + r'"[^>]*/>'
        def edit(match):
            text = re.sub(r'\s+(contype|conaffinity)="[^"]*"', '', match.group())
            return text[:-2] + ' contype="0" conaffinity="0"/>'
        source, count = re.subn(pattern, edit, source)
        assert count == 1, name
    # No formatting, asset, body, weld or option change accompanies the edit.
    XML.write_text(source)
    pairs = root.findall('.//contact/pair')
    relevant = [dict(p.attrib) for p in pairs if p.get('geom1') in targets() or p.get('geom2') in targets()]
    assert not relevant, ('explicit gripper contact pair would override masks', relevant)
    return root


def audit():
    source = generate()
    a = mujoco.MjModel.from_xml_path(str(ORIGINAL_XML))
    b = mujoco.MjModel.from_xml_path(str(XML))
    entries = registry(a)
    rows = []
    for arm in range(3):
        subtree = set(descendants(a,a.body(names(arm)['distal']).id))
        expected = {a.geom(n).id for n in targets()[arm*7:(arm+1)*7]}
        actual = {g for g in range(a.ngeom) if a.geom_bodyid[g] in subtree and (a.geom_contype[g] or a.geom_conaffinity[g])}
        assert actual == expected, ('unexplained gripper collision collection', actual, expected)
        for gid in sorted(expected):
            name=a.geom(gid).name
            rows.append(dict(arm=arm+1,geom_id=gid,geom=name,body_id=int(a.geom_bodyid[gid]),
                body=a.body(int(a.geom_bodyid[gid])).name,mesh_id=int(a.geom_dataid[gid]),
                mesh=a.mesh(int(a.geom_dataid[gid])).name,
                original_contype=int(a.geom_contype[gid]),original_conaffinity=int(a.geom_conaffinity[gid]),
                derived_contype=int(b.geom_contype[gid]),derived_conaffinity=int(b.geom_conaffinity[gid])))
    with (OUT/'DISABLED_GRIPPER_GEOMS.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    write(OUT/'DISABLED_GEOMS.json',rows)
    # Check every exposed model array, not just the selected inertial fields.
    # MuJoCo omits convex collision hulls for now-visual-only mesh assets and
    # rebuilds BVH addresses. Vertex/face/normal render buffers remain equal.
    allowed={'geom_contype','geom_conaffinity','body_contype','body_conaffinity',
        'body_bvhadr','body_bvhnum','bvh_aabb','bvh_child','bvh_depth','bvh_nodeid',
        'mesh_bvhadr','mesh_graph','mesh_graphadr','mesh_polyadr','mesh_polymap',
        'mesh_polymapadr','mesh_polymapnum','mesh_polynormal','mesh_polynum',
        'mesh_polyvert','mesh_polyvertadr','mesh_polyvertnum'}
    collision_sizes={'nbuffer','nbvh','nbvhstatic','nmeshgraph','nmeshpoly','nmeshpolymap','nmeshpolyvert'}
    differences={};same=[];scalar_differences={}
    for key in dir(a):
        if key.startswith('_'):continue
        av,bv=getattr(a,key),getattr(b,key)
        if isinstance(av,np.ndarray):
            if np.array_equal(av,bv):same.append(key)
            else:
                differences[key]=dict(shape_before=av.shape,shape_after=bv.shape,
                    indices=np.argwhere(av!=bv) if av.shape==bv.shape else [],
                    max_abs=float(np.max(abs(av.astype(float)-bv.astype(float)))) if av.shape==bv.shape and av.dtype.kind in 'fiu' else None,
                    explained=key in allowed)
        elif isinstance(av,(int,float,str,bytes)) and av!=bv:
            scalar_differences[key]=dict(before=av.decode(errors='replace') if isinstance(av,bytes) else av,
                after=bv.decode(errors='replace') if isinstance(bv,bytes) else bv)
    # Collision masks can change derived broad-phase flags only. All indices,
    # mesh assets, visual properties and explicit inertias must be identical.
    ids=np.array([a.geom(n).id for n in targets()])
    mask_exact=all(np.array_equal(np.flatnonzero(getattr(a,k)!=getattr(b,k)),np.sort(ids)) for k in ('geom_contype','geom_conaffinity'))
    ma,da=make_original();mb,db=make_state()
    geometry={}
    for arm,r in enumerate(entries):
        for label,sid in [('eef',r['eef']),('grasp',r['payload_site'])]:
            geometry[f'{arm}_{label}_position']=float(np.max(abs(da.site_xpos[sid]-db.site_xpos[sid])))
            geometry[f'{arm}_{label}_rotation']=float(np.max(abs(da.site_xmat[sid]-db.site_xmat[sid])))
        geometry[f'{arm}_Jacobian']=float(np.max(abs(jacobian(ma,da,r['eef'])-jacobian(mb,db,r['eef']))))
    G=lambda m,d:np.hstack(blocks(d.xipos[m.body('transport_object').id],np.array([d.site_xpos[r['eef']] for r in entries])))
    geometry['grasp_matrix']=float(np.max(abs(G(ma,da)-G(mb,db))))
    J1,J2=dense_constraint_jacobian(ma,da),dense_constraint_jacobian(mb,db)
    welds=[]
    for r in entries:
        select=lambda d:np.flatnonzero((d.efc_type[:d.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(d.efc_id[:d.nefc]==r['equality']))
        x,y=select(da),select(db)
        welds.append(dict(equality=r['equality'],rows_before=len(x),rows_after=len(y),
            rank_before=int(np.linalg.matrix_rank(J1[x])),rank_after=int(np.linalg.matrix_rank(J2[y])),
            J_difference=float(np.max(abs(J1[x]-J2[y])))))
    touches=[dict(id=i,name=b.sensor(i).name,address=int(b.sensor_adr[i]),site=int(b.sensor_objid[i]))
        for i in range(b.nsensor) if b.sensor_type[i]==mujoco.mjtSensor.mjSENS_TOUCH]
    eqids=[r['equality'] for r in entries]
    selected1=np.flatnonzero((da.efc_type[:da.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&np.isin(da.efc_id[:da.nefc],eqids))
    selected2=np.flatnonzero((db.efc_type[:db.nefc]==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&np.isin(db.efc_id[:db.nefc],eqids))
    combined_weld_rank=[int(np.linalg.matrix_rank(J1[selected1])),int(np.linalg.matrix_rank(J2[selected2]))]
    collision_meshes=set(map(int,a.geom_dataid[ids]))
    removed_hulls=set(map(int,np.flatnonzero(a.mesh_polynum!=b.mesh_polynum)))
    removed_bodies=set(map(int,np.flatnonzero(a.body_bvhnum!=b.body_bvhnum)))
    derived_cache_scope=removed_hulls==collision_meshes and removed_bodies==set(map(int,a.geom_bodyid[ids]))
    passed=mask_exact and set(scalar_differences)<=collision_sizes and derived_cache_scope and all(v['explained'] for v in differences.values()) and max(geometry.values())==0
    passed &= np.array_equal(da.qpos,db.qpos) and np.array_equal(da.qvel,db.qvel)
    passed &= all(w['rows_before']==w['rows_after']==6 and w['rank_after']==6 and w['J_difference']==0 for w in welds)
    passed &= combined_weld_rank==[18,18]
    result=dict(passed=bool(passed),original_xml=str(ORIGINAL_XML),derived_xml=str(XML),
        original_sha256=sha(ORIGINAL_XML),derived_sha256=sha(XML),target_count=len(rows),
        counts={k:int(getattr(b,k)) for k in ('nbody','njnt','nq','nv','nu','nsensor','nsite','ngeom','neq','npair','nexclude')},
        identical_model_arrays=same,array_differences=differences,scalar_differences=scalar_differences,
        geometry_errors=geometry,collision_hull_cache_scope_exact=derived_cache_scope,
        collision_cache_explanation='disabled gripper meshes no longer need convex collision hulls; BVH/mesh graph/poly arrays and their offsets/counts are compiler-derived collision caches; render vertices/faces/normals and all inertias are bit-identical',
        initial_state_equal=bool(np.array_equal(da.qpos,db.qpos) and np.array_equal(da.qvel,db.qvel)),
        active_welds=welds,combined_weld_rank=combined_weld_rank,
        explicit_pairs=b.npair,exclude_rules_unchanged=np.array_equal(a.exclude_signature,b.exclude_signature),
        touches=touches,timestep=float(b.opt.timestep),global_contact_disabled=bool(b.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT))
    write(OUT/'MODEL_COMPARISON.json',result);write(OUT/'MODEL_DYNAMICS_PARITY.json',result)
    gate(1,passed,'MODEL_COMPARISON.json')
    write(OUT/'INITIAL_CONTACT_SCOPE.json',contact_scope(mb,db))
    print('MODEL',passed,'targets',len(rows),'differences',list(differences),flush=True)
    return result


def make_original():
    from developsuit.g2a_n3.common import make_state as original
    return original()


def contact_scope(m,d):
    grippers=[set(descendants(m,m.body(names(i)['distal']).id)) for i in range(3)]
    robots=[set(descendants(m,m.body(names(i)['base']).id)) for i in range(3)]
    payload=m.body('transport_object').id;ground=m.geom('work_plane').id
    counts=np.zeros(len(CATEGORIES),int);forces=np.zeros(len(CATEGORIES));pairs=[];bad=False
    for index,c in enumerate(d.contact):
        gids=list(map(int,c.geom));bids=list(map(int,m.geom_bodyid[gids]));owners=[]
        for body in bids:owners.append(next((i for i,subtree in enumerate(robots) if body in subtree),-1))
        grip=[next((i for i,subtree in enumerate(grippers) if body in subtree),-1) for body in bids]
        if payload in bids:
            other=1-bids.index(payload)
            category='gripper_payload' if grip[other]>=0 else 'other_link_payload' if owners[other]>=0 else 'payload_environment'
            bad=True
        elif ground in gids and any(body==m.body(names(i)['base']).id for body in bids for i in range(3)):
            category='base_ground'
        elif any(i>=0 for i in grip) and owners[0]!=owners[1] and min(owners)>=0:
            category='gripper_other_robot'
        elif (min(owners)<0 and max(owners)>=0):category='other_link_environment'
        else:category='other'
        if any(i>=0 for i in grip):bad=True
        force=np.zeros(6);mujoco.mj_contactForce(m,d,index,force)
        j=CATEGORIES.index(category);counts[j]+=1;forces[j]+=np.linalg.norm(force)
        pairs.append(dict(index=index,geom=gids,body=bids,owner=owners,gripper_owner=grip,category=category,
            distance=float(c.dist),position=c.pos.copy(),frame=c.frame.copy(),force=force,
            efc_address=int(c.efc_address),dim=int(c.dim)))
    return dict(counts=counts,force_norm_sum=forces,pairs=pairs,passed=not bad,
        categories=CATEGORIES,weld_active=np.array([d.eq_active[m.equality(names(i)['weld']).id] for i in range(3)]))
