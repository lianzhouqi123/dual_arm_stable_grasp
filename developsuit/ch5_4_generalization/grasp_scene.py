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
