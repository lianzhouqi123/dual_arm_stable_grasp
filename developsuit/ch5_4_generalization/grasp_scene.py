"""Build the generalization inputs with inset payload grasp points.

The archived controller state is retained, while the model, calibration,
closed-chain arm poses, and measurement packet are rebuilt for the changed
grasp geometry.  No physics step is used during preparation.
"""
from __future__ import annotations

import copy
import gzip
import pickle
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from developsuit.g1_n3.scene import quat_wxyz, solve_ik, tool_rotation
from developsuit.g2a_n3.common import registry
from developsuit.g2a_n3.measurement import NArmAcquisition
from .configuration import GRASP_INSET_M, GRASP_RADIUS_M

ROOT = Path(__file__).resolve().parents[2]
OMNI_ASSETS_XML = ROOT / "developsuit/assets/robots/omni_chassis_assets.xml"
BASELINE_XML = ROOT / "developsuit/assets/robots/mobile_robot.xml"


def _fmt(values):
    return " ".join(f"{float(value):.17g}" for value in np.ravel(values))


def _add_omni_chassis(tree: ET.ElementTree) -> int:
    """Add the shared demo chassis visuals while retaining the physics proxies."""
    root = tree.getroot()
    asset = root.find("asset")
    worldbody = root.find("worldbody")
    compiler = root.find("compiler")
    if asset is None or worldbody is None or compiler is None:
        raise ValueError("model is missing asset, worldbody, or compiler")

    shared = ET.parse(OMNI_ASSETS_XML).getroot()
    shared_assets = [copy.deepcopy(item) for item in shared]
    shared_names = {"omni_chassis_visual", "tex_omni_chassis", "mat_omni_chassis"}
    asset[:] = [existing for existing in asset if existing.get("name") not in shared_names]
    for item in shared_assets:
        if item.tag == "mesh":
            item.set("file", str(ROOT / "developsuit/assets/robots/meshes/omni_chassis/omni_chassis.obj"))
        elif item.tag == "texture":
            item.set("file", str(ROOT / "developsuit/assets/robots/meshes/omni_chassis/omni_chassis_palette.png"))
        asset.append(item)

    base_links = []
    for body in worldbody.findall("body"):
        match = re.fullmatch(r"base_link(_\d+)?", body.get("name", ""))
        if match:
            base_links.append((body, match.group(1) or ""))
    if not base_links:
        raise ValueError("model has no base_link bodies")

    for body, suffix in base_links:
        proxy = body.find(f"geom[@name='arm_root_cube{suffix}']")
        if proxy is None:
            raise ValueError(f"{body.get('name')} has no arm_root_cube proxy")
        proxy.set("rgba", "0 0 0 0")
        mount = body.find(f"body[@name='arm_mount{suffix}']/geom[@name='arm_mount_geom{suffix}']")
        if mount is not None:
            mount.set("rgba", "0.25 0.25 0.25 0")

        visual_name = f"omni_chassis_visual{suffix}"
        visual = body.find(f"geom[@name='{visual_name}']")
        if visual is None:
            visual = ET.SubElement(body, "geom")
        visual.attrib.clear()
        visual.attrib.update(name=visual_name, type="mesh", mesh="omni_chassis_visual",
                             material="mat_omni_chassis", mass="0",
                             contype="0", conaffinity="0")
    return len(base_links)


def _inset_site(site: ET.Element, *, com_xy: np.ndarray,
                cylinder_center_xy: np.ndarray, grasp_radius: float) -> np.ndarray:
    old = np.fromstring(site.get("pos", "0 0 0"), sep=" ")
    direction = old[:2] - com_xy
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        raise ValueError(f"grasp site {site.get('name')} is at the payload COM")
    direction /= norm
    com_to_axis = com_xy - cylinder_center_xy
    linear = float(np.dot(com_to_axis, direction))
    discriminant = linear * linear + grasp_radius * grasp_radius - float(np.dot(com_to_axis, com_to_axis))
    if discriminant < 0.0:
        raise ValueError(f"COM ray for {site.get('name')} misses the inset cylinder")
    distance = -linear + float(np.sqrt(discriminant))
    xy = com_xy + distance * direction
    beta = float(np.arctan2(xy[1] - cylinder_center_xy[1],
                            xy[0] - cylinder_center_xy[0]))
    site.set("pos", _fmt([xy[0], xy[1], old[2]]))
    site.set("quat", _fmt(quat_wxyz(tool_rotation(beta))))
    return np.r_[xy, old[2], quat_wxyz(tool_rotation(beta))]


def _axis_symmetric_site(site: ET.Element, *, cylinder_center_xy: np.ndarray,
                         grasp_radius: float, angle_deg: float) -> np.ndarray:
    """Place a grasp at a fixed angle around the payload cylinder axis."""
    old = np.fromstring(site.get("pos", "0 0 0"), sep=" ")
    angle = float(np.deg2rad(angle_deg))
    xy = cylinder_center_xy + grasp_radius * np.array([np.cos(angle), np.sin(angle)])
    site.set("pos", _fmt([xy[0], xy[1], old[2]]))
    site.set("quat", _fmt(quat_wxyz(tool_rotation(angle))))
    return np.r_[xy, old[2], quat_wxyz(tool_rotation(angle))]


def generate_standalone_model(path: Path, *, n: int, angles_deg) -> dict:
    """Generate an n-arm model directly from the checked-in dual-arm MJCF.

    Only the copy in the experiment output is edited.
    """
    if n < 2 or len(angles_deg) != n:
        raise ValueError("standalone model requires one angle per arm")
    tree = ET.parse(BASELINE_XML)
    root = tree.getroot(); root.set("model", f"standalone_n{n}")
    root.find("compiler").set("meshdir", str(BASELINE_XML.parent / "meshes"))
    include = root.find("./asset/include")
    if include is not None:
        include.set("file", str(OMNI_ASSETS_XML))
    root.findall("option")[0].set("timestep", "0.001")
    world = root.find("worldbody"); first = world.find("body[@name='base_link']")
    if first is None: raise ValueError("baseline model has no base_link")
    original_names = {e.get("name") for e in first.iter() if e.get("name")}
    for arm in range(3, n + 1):
        suffix = f"_{arm}"; mapping = {name: name + suffix for name in original_names}
        clone = copy.deepcopy(first)
        for element in clone.iter():
            for key, value in list(element.attrib.items()):
                if value in mapping and key not in ('mesh','material'): element.set(key, mapping[value])
                elif key == "name": element.set(key, value + suffix)
        world.append(clone)
        for section in ("equality", "contact", "actuator", "sensor"):
            container = root.find(section)
            if container is None: continue
            for element in list(container):
                if any(value in original_names for value in element.attrib.values()):
                    new = copy.deepcopy(element)
                    for item in new.iter():
                        for key, value in list(item.attrib.items()):
                            if value in mapping: item.set(key, mapping[value])
                            elif key == "name": item.set(key, value + suffix)
                    if new.tag == "weld":
                        new.set("name", f"grasp_weld_left{suffix}")
                        new.set("site2", f"grasp_on_object_{arm}")
                    container.append(new)
    payload = world.find("body[@name='transport_object']")
    if payload is None: raise ValueError("baseline model has no transport_object")
    cylinder = payload.find("geom[@name='transport_object_geom']")
    center = np.fromstring(cylinder.get("pos", "0 0 0"), sep=" ")[:2]
    for site in list(payload.findall("site")):
        if site.get("name", "").startswith("grasp_on_object_"): payload.remove(site)
    grasp_rows=[]
    old_z=0.
    for i, angle in enumerate(angles_deg, 1):
        xy=center + GRASP_RADIUS_M*np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        pose=np.r_[xy, old_z, quat_wxyz(tool_rotation(np.deg2rad(angle)))]
        ET.SubElement(payload, "site", name=f"grasp_on_object_{i}",
                      pos=_fmt(xy.tolist()+[old_z]), quat=_fmt(pose[3:]),
                      type="sphere", size="0.006", rgba="0.2 0.7 1 1")
        grasp_rows.append(pose)
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  "); tree.write(path, encoding="utf-8", xml_declaration=True)
    return dict(grasp_pose_object=np.asarray(grasp_rows), angles_deg=list(map(float, angles_deg)),
                source_model=str(BASELINE_XML), standalone=True)


def build_case(source_dir: Path, destination_dir: Path, *, n: int,
               axis_angles_deg=None) -> dict:
    """Create one inset-grasp model/archive pair from a frozen case."""
    source_dir = Path(source_dir)
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    source_xml = source_dir / "model.xml"
    tree = ET.parse(source_xml)
    chassis_count = _add_omni_chassis(tree)
    payload = tree.getroot().find("./worldbody/body[@name='transport_object']")
    if payload is None:
        raise ValueError(f"transport_object missing from {source_xml}")
    cylinder = payload.find("geom[@name='transport_object_geom']")
    if cylinder is None or cylinder.get("type") != "cylinder":
        raise ValueError(f"transport_object_geom is not a cylinder in {source_xml}")
    cylinder_size = np.fromstring(cylinder.get("size", ""), sep=" ")
    cylinder_pos = np.fromstring(cylinder.get("pos", "0 0 0"), sep=" ")
    if cylinder_size.size < 2 or cylinder_pos.size != 3:
        raise ValueError(f"invalid payload cylinder geometry in {source_xml}")
    cylinder_radius = float(cylinder_size[0])
    cylinder_center_xy = cylinder_pos[:2]
    grasp_radius = cylinder_radius - GRASP_INSET_M
    if abs(grasp_radius - GRASP_RADIUS_M) > 1e-12:
        raise ValueError(f"expected inset grasp radius {GRASP_RADIUS_M}, got {grasp_radius}")
    with gzip.open(source_dir / "ARCHIVED_INITIAL.pkl.gz", "rb") as stream:
        old_archive = pickle.load(stream)
    source_model = old_archive["data"].model
    com_xy = source_model.body_ipos[source_model.body("transport_object").id, :2].copy()
    grasps = []
    grasp_sites = [site for site in payload.findall("site")
                   if site.get("name", "").startswith("grasp_on_object_")]
    if axis_angles_deg is not None:
        if len(axis_angles_deg) != len(grasp_sites):
            raise ValueError(f"expected {len(grasp_sites)} axis angles, got {len(axis_angles_deg)}")
        for site, angle_deg in zip(grasp_sites, axis_angles_deg):
            grasps.append(_axis_symmetric_site(site,
                                                cylinder_center_xy=cylinder_center_xy,
                                                grasp_radius=grasp_radius,
                                                angle_deg=angle_deg))
    else:
        for site in grasp_sites:
            if site.get("name", "").startswith("grasp_on_object_"):
                grasps.append(_inset_site(site, com_xy=com_xy,
                                          cylinder_center_xy=cylinder_center_xy,
                                          grasp_radius=grasp_radius))
    if len(grasps) != n:
        raise ValueError(f"expected {n} grasp sites, found {len(grasps)}")
    if chassis_count != n:
        raise ValueError(f"expected {n} omni chassis, found {chassis_count}")
    xml = destination_dir / "model.xml"
    ET.indent(tree, space="  ")
    tree.write(xml, encoding="utf-8", xml_declaration=True)

    old_data = old_archive["data"]
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    data.qpos[:] = old_data.qpos
    data.qvel[:] = old_data.qvel
    data.time = float(old_data.time)
    data.eq_active[:] = old_data.eq_active
    entries = registry(model, count=n)
    for entry in entries:
        data.eq_active[entry["equality"]] = False
    mujoco.mj_forward(model, data)

    ik = []
    for i, entry in enumerate(entries):
        best, _ = solve_ik(model, data, i, seed=data.qpos[entry["joint_qpos"]].copy())
        if best["cost"] > 1e-8 or not best["elbow_up"]:
            raise RuntimeError(f"inset grasp IK failed for arm {i}: {best}")
        ik.append(best)
    for entry in entries:
        data.eq_active[entry["equality"]] = True
    mujoco.mj_forward(model, data)
    residual = [np.max(np.abs(data.site_xpos[e["eef"]] - data.site_xpos[e["payload_site"]]))
                for e in entries]
    if max(residual, default=0.0) > 1e-8:
        raise RuntimeError(f"inset grasp weld residual too large: {residual}")

    acquisition = NArmAcquisition(model, entries)
    # Archived cases with a nonzero control tick enter with the previous
    # completed measurement available; the axis-symmetric G2 case starts at tick 0.
    initial_tick = int(old_archive["state"]["tick"])
    sample_time = float(data.time) if initial_tick == 0 else float(data.time) - 0.001
    acquisition.collect(model, data, sample_qpos=data.qpos.copy(),
                        sample_qvel=data.qvel.copy(), sample_time=sample_time)
    calibration = copy.deepcopy(old_archive["calibration"])
    calibration["grasps"] = np.asarray(grasps, dtype=float)
    archive = copy.deepcopy(old_archive)
    archive["data"] = data
    archive["calibration"] = calibration
    archive["acquisition"] = acquisition
    archive["metadata"] = dict(archive.get("metadata", {}),
                                grasp_radius_m=GRASP_RADIUS_M,
                                grasp_radius_reference="transport_object cylinder axis in body XY",
                                grasp_symmetry_reference=("transport_object_geom local center"
                                                          if axis_angles_deg is not None else None),
                                grasp_axis_angles_deg=(list(map(float, axis_angles_deg))
                                                       if axis_angles_deg is not None else None),
                                payload_com_offset_body_m=com_xy.tolist(),
                                grasp_geometry_rebuilt=True,
                                physical_preparation_steps=0,
                                inset_ik_joint_states=[item["q"] for item in ik])
    with gzip.open(destination_dir / "ARCHIVED_INITIAL.pkl.gz", "wb", compresslevel=1) as stream:
        pickle.dump(archive, stream, protocol=5)
    return dict(grasp_radius_m=GRASP_RADIUS_M,
                cylinder_radius_m=cylinder_radius,
                radial_inset_m=GRASP_INSET_M,
                radius_reference="transport_object cylinder axis in body XY",
                symmetry_reference=("payload cylinder axis" if axis_angles_deg is not None else None),
                axis_angles_deg=(list(map(float, axis_angles_deg)) if axis_angles_deg is not None else None),
                grasp_sites_body=np.asarray(grasps),
                weld_residual_peak_m=float(max(residual, default=0.0)),
                ik_joint_states=[item["q"] for item in ik],
                omni_chassis_count=chassis_count,
                omni_chassis_mesh="omni_chassis_visual",
                model_source=str(source_xml),
                archive_source=str(source_dir / "ARCHIVED_INITIAL.pkl.gz"))


def build_standalone_case(destination_dir: Path, *, n: int, angles_deg,
                          task_schedule: dict | None = None) -> dict:
    """Create model, closed-chain initial state, archive and schedule locally."""
    import gzip, json, pickle
    import mujoco
    from developsuit.g1_n3.scene import names as arm_names, solve_ik, set_gripper
    from developsuit.g2a_n3.common import registry
    from developsuit.g2a_n3.measurement import NArmAcquisition
    from developsuit.g2b_n3.runtime import Runtime as BaseRuntime
    from developsuit.runtime import local_fullband_plant as plant
    from demo.demo_local_fullband_admittance_full_demo import CALIBRATION_PATH
    destination_dir=Path(destination_dir); destination_dir.mkdir(parents=True,exist_ok=True)
    xml=destination_dir/'model.xml'; geometry=generate_standalone_model(xml,n=n,angles_deg=angles_deg)
    model=mujoco.MjModel.from_xml_path(str(xml)); data=mujoco.MjData(model)
    # Place bases on a unit circle and close each arm on its generated grasp.
    for i,angle in enumerate(angles_deg):
        ns=arm_names(i); phi=np.deg2rad(angle)
        for name,value in zip(ns['base_joints'],(np.cos(phi),np.sin(phi),phi+np.pi)):
            data.qpos[model.joint(name).qposadr[0]]=value
        set_gripper(model,data,i,-.4)
    for entry in range(model.neq):
        if model.eq_type[entry]==mujoco.mjtEq.mjEQ_WELD:
            data.eq_active[entry]=False
    mujoco.mj_forward(model,data)
    entries=registry(model,count=n)
    ik=[]
    for i,entry in enumerate(entries):
        best,_=solve_ik(model,data,i)
        if best['cost'] > 1e-8 or not best['elbow_up']:
            raise RuntimeError(f'Generated grasp IK failed for arm {i}: {best}')
        ik.append(best)
        data.qpos[entry['joint_qpos']]=best['q']
    for entry in entries: data.eq_active[entry['equality']]=True
    mujoco.mj_forward(model,data); data.time=8.5; mujoco.mj_forward(model,data)
    calibration=plant._load_calibration(CALIBRATION_PATH)
    calibration['grasps']=np.asarray(geometry['grasp_pose_object'],dtype=float)
    residual=[float(np.max(np.abs(data.site_xpos[e['eef']]-data.site_xpos[e['payload_site']]))) for e in entries]
    if max(residual)>1e-8:
        raise RuntimeError(f'Generated weld residual too large: {residual}')
    base=BaseRuntime(model,data,xml,calibration,tick=0,previous=np.zeros(6*n),secondary_enabled=False)
    acquisition=NArmAcquisition(model,entries)
    acquisition.collect(model,data,sample_qpos=data.qpos.copy(),sample_qvel=data.qvel.copy(),sample_time=8.5)
    state={key:copy.deepcopy(getattr(base,key)) for key in ('controller','locals','hf_nodes','smoothers','previous','tick','time_origin','last_motion_epoch','read_counts','network')}
    archive=dict(data=data,state=state,network=[],acquisition=acquisition,observer_count=0,calibration=calibration,
                 metadata=dict(standalone=True,physical_preparation_steps=0,angles_deg=list(map(float,angles_deg))))
    with gzip.open(destination_dir/'ARCHIVED_INITIAL.pkl.gz','wb',compresslevel=1) as stream: pickle.dump(archive,stream,protocol=5)
    if task_schedule is not None:
        np.savez_compressed(destination_dir/'TASK_SCHEDULE.npz',**task_schedule)
    provenance=dict(initial='generated from current mobile_robot.xml; no historical archive',model=str(xml),
                    schedule='generated by current demo task builder',angles_deg=list(map(float,angles_deg)),
                    grasp_geometry=geometry,ik_joint_states=[x['q'] for x in ik],weld_residual_peak_m=max(residual),physical_preparation_steps=0)
    (destination_dir/'INPUT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
    return provenance
