"""Build fixed-base arm dynamics models from MuJoCo MJCF files.

The scene MJCF files in this project contain a mobile base, an arm mount, a
six-axis arm, and a gripper in one kinematic tree.  This module extracts the
specified arm subtree and constructs a fixed-base Pinocchio model from the
``body``, ``joint``, and ``inertial`` elements.  Optional fixed attachment
subtrees, such as a gripper approximated at its zero joint configuration, can
be rigidly merged into their nearest selected arm joint during initialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np


_IDENTITY_ROTATION = np.eye(3, dtype=np.float64)
_ZERO_TRANSLATION = np.zeros(3, dtype=np.float64)


@dataclass(frozen=True)
class ArmLinkParameters:
    """Inertial and joint parameters extracted for one arm link.

    ``joint_name`` is ``None`` for a fixed link.  All poses are expressed in
    the local MuJoCo body frame.  The inertia matrix is about the center of
    mass and is expressed in that same frame.
    """

    body_name: str
    joint_name: Optional[str]
    joint_type: Optional[str]
    joint_axis: Optional[np.ndarray]
    body_translation: np.ndarray
    body_rotation: np.ndarray
    joint_translation: np.ndarray
    mass: float
    center_of_mass: np.ndarray
    inertia: np.ndarray
    armature: float = 0.0


class PinocchioArmDynamics:
    """Fixed-base Pinocchio dynamics for one selected arm in a MuJoCo MJCF.

    Parameters
    ----------
    xml_path:
        Path to the MuJoCo XML file.
    arm_root_body:
        Name of the fixed body at the root of the arm.  Its inertial element is
        included because it belongs to the arm; all of its ancestors are
        excluded as mobile-base or mount dynamics.
    joint_names:
        Ordered arm joint names.  The returned matrix uses this same order.
    fixed_body_subtrees:
        Optional body names whose complete descendant trees are treated as
        rigid attachments.  Every inertial body in such a tree is transformed
        at the MJCF zero joint configuration and appended to the nearest
        selected arm joint.  Joints and their armature/damping/friction terms
        inside the attachment are deliberately ignored.

    Notes
    -----
    The extractor supports the hinge and slide joints used by this project.
    Each selected joint must be on a path below ``arm_root_body`` without an
    unselected movable joint in between.  This prevents silently treating
    omitted base or gripper joints as fixed links.
    """

    def __init__(
        self,
        xml_path: str | Path,
        arm_root_body: str,
        joint_names: Sequence[str],
        fixed_body_subtrees: Sequence[str] = (),
    ) -> None:
        self.xml_path = Path(xml_path).expanduser().resolve()
        if not self.xml_path.is_file():
            raise FileNotFoundError(f"MuJoCo XML not found: {self.xml_path}")

        self.arm_root_body = str(arm_root_body)
        self.joint_names = tuple(str(name) for name in joint_names)
        if not self.joint_names:
            raise ValueError("joint_names must contain at least one arm joint")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError(f"joint_names must be unique, got {self.joint_names}")
        self.fixed_body_subtrees = tuple(str(name) for name in fixed_body_subtrees)
        if len(set(self.fixed_body_subtrees)) != len(self.fixed_body_subtrees):
            raise ValueError(
                "fixed_body_subtrees must be unique, got "
                f"{self.fixed_body_subtrees}"
            )

        self._pin = self._import_pinocchio()
        self._xml_root = ET.parse(self.xml_path).getroot()
        self._angle_in_degrees = self._compiler_uses_degrees(self._xml_root)
        self._body_by_name = self._index_bodies(self._xml_root)
        try:
            self._root_body = self._body_by_name[self.arm_root_body]
        except KeyError as exc:
            raise ValueError(
                f"Arm root body '{self.arm_root_body}' was not found in {self.xml_path}"
            ) from exc
        missing_fixed_bodies = set(self.fixed_body_subtrees).difference(self._body_by_name)
        if missing_fixed_bodies:
            raise ValueError(
                f"Fixed attachment bodies were not found in {self.xml_path}: "
                f"{sorted(missing_fixed_bodies)}"
            )

        self.link_parameters = self._extract_link_parameters()
        self.model, self._joint_ids, self._joint_armatures = self._build_model()
        self.data = self.model.createData()
        self._q_indices = np.asarray(
            [int(self.model.idx_qs[joint_id]) for joint_id in self._joint_ids], dtype=np.int32
        )
        self._v_indices = np.asarray(
            [int(self.model.idx_vs[joint_id]) for joint_id in self._joint_ids], dtype=np.int32
        )

        if self.model.nq != len(self.joint_names) or self.model.nv != len(self.joint_names):
            raise RuntimeError(
                "The extracted arm model must have one configuration and velocity "
                f"coordinate per selected joint, got nq={self.model.nq}, nv={self.model.nv}."
            )

    @classmethod
    def from_mjcf(
        cls,
        xml_path: str | Path,
        arm_root_body: str,
        joint_names: Sequence[str],
        fixed_body_subtrees: Sequence[str] = (),
    ) -> "PinocchioArmDynamics":
        """Create one arm dynamics object from an MJCF file."""

        return cls(
            xml_path=xml_path,
            arm_root_body=arm_root_body,
            joint_names=joint_names,
            fixed_body_subtrees=fixed_body_subtrees,
        )

    @property
    def nq(self) -> int:
        """Number of arm configuration coordinates."""

        return int(self.model.nq)

    @property
    def nv(self) -> int:
        """Number of arm velocity coordinates."""

        return int(self.model.nv)

    @property
    def total_mass(self) -> float:
        """Total mass of the extracted arm and its fixed attachments."""

        return float(sum(float(inertia.mass) for inertia in self.model.inertias))

    def mass_matrix(self, q: Sequence[float]) -> np.ndarray:
        """Return the arm inertia matrix ``Mr(q)`` in ``joint_names`` order.

        ``q`` must contain one value per requested hinge/slide joint, in the
        same order passed to the constructor.  Joint armature values, when
        present in the XML, are added to the returned diagonal to match the
        generalized inertia convention used by MuJoCo.
        """

        q_input = np.asarray(q, dtype=np.float64)
        if q_input.shape != (self.nq,):
            raise ValueError(f"q must have shape ({self.nq},), got {q_input.shape}")
        if not np.all(np.isfinite(q_input)):
            raise ValueError("q must contain only finite values")

        q_model = np.asarray(self._pin.neutral(self.model), dtype=np.float64)
        q_model[self._q_indices] = q_input
        mass = np.asarray(self._pin.crba(self.model, self.data, q_model), dtype=np.float64)

        # Pinocchio CRBA stores the authoritative result in the upper triangle.
        mass = np.triu(mass)
        mass = mass + mass.T - np.diag(np.diag(mass))
        mass = mass[np.ix_(self._v_indices, self._v_indices)]
        mass[np.diag_indices_from(mass)] += self._joint_armatures
        return mass

    def Mr(self, q: Sequence[float]) -> np.ndarray:
        """Alias for :meth:`mass_matrix`, using the paper's ``Mr`` notation."""

        return self.mass_matrix(q)

    def _build_model(self):
        model = self._pin.Model()
        joint_ids: Dict[str, int] = {}
        joint_armatures: Dict[str, float] = {}
        appended_fixed_bodies: set[str] = set()

        root_inertial = self._parse_inertial(self._root_body)
        if root_inertial is not None:
            inertia, inertial_placement = root_inertial
            model.appendBodyToJoint(0, inertia, inertial_placement)

        self._append_selected_descendants(
            body=self._root_body,
            parent_joint_id=0,
            parent_to_body=self._pin.SE3.Identity(),
            model=model,
            joint_ids=joint_ids,
            joint_armatures=joint_armatures,
            appended_fixed_bodies=appended_fixed_bodies,
        )

        missing = set(self.joint_names).difference(joint_ids)
        if missing:
            raise ValueError(
                f"The requested joints are not descendants of '{self.arm_root_body}': "
                f"{sorted(missing)}"
            )
        missing_fixed_bodies = set(self.fixed_body_subtrees).difference(appended_fixed_bodies)
        if missing_fixed_bodies:
            raise ValueError(
                "Fixed attachment bodies must be descendants of a selected arm joint; "
                f"not attached: {sorted(missing_fixed_bodies)}"
            )
        ordered_joint_ids = tuple(joint_ids[name] for name in self.joint_names)
        ordered_armatures = np.asarray(
            [joint_armatures[name] for name in self.joint_names], dtype=np.float64
        )
        return model, ordered_joint_ids, ordered_armatures

    def _append_selected_descendants(
        self,
        body: ET.Element,
        parent_joint_id: int,
        parent_to_body,
        model,
        joint_ids: Dict[str, int],
        joint_armatures: Dict[str, float],
        appended_fixed_bodies: set[str],
    ) -> None:
        for child_body in body.findall("body"):
            child_name = child_body.get("name")
            if child_name in self.fixed_body_subtrees:
                self._append_fixed_subtree(
                    body=child_body,
                    parent_joint_id=parent_joint_id,
                    parent_to_body=parent_to_body,
                    model=model,
                )
                appended_fixed_bodies.add(str(child_name))
                continue
            if not self._subtree_contains_requested_joint(child_body):
                continue

            body_placement = self._body_placement(child_body)
            parent_to_child = parent_to_body * body_placement
            selected_joints = [
                joint
                for joint in child_body.findall("joint")
                if joint.get("name") in self.joint_names
            ]
            unselected_joints = [
                joint
                for joint in child_body.findall("joint")
                if joint.get("name") not in self.joint_names
            ]
            if unselected_joints:
                names = [joint.get("name", "<unnamed>") for joint in unselected_joints]
                raise ValueError(
                    f"Found unselected movable joint(s) {names} on the path from "
                    f"'{self.arm_root_body}' to a selected arm joint."
                )
            if len(selected_joints) > 1:
                raise ValueError(
                    f"Body '{child_body.get('name', '<unnamed>')}' has more than one selected joint."
                )

            if not selected_joints:
                inertial = self._parse_inertial(child_body)
                if inertial is not None:
                    inertia, inertial_placement = inertial
                    model.appendBodyToJoint(
                        parent_joint_id,
                        inertia,
                        parent_to_child * inertial_placement,
                    )
                self._append_selected_descendants(
                    body=child_body,
                    parent_joint_id=parent_joint_id,
                    parent_to_body=parent_to_child,
                    model=model,
                    joint_ids=joint_ids,
                    joint_armatures=joint_armatures,
                    appended_fixed_bodies=appended_fixed_bodies,
                )
                continue

            joint = selected_joints[0]
            joint_name = str(joint.get("name"))
            if joint_name in joint_ids:
                raise ValueError(f"Joint '{joint_name}' is defined more than once")
            joint_placement = self._joint_placement(joint)
            joint_model = self._joint_model(joint)
            joint_id = model.addJoint(
                parent_joint_id,
                joint_model,
                parent_to_child * joint_placement,
                joint_name,
            )
            joint_ids[joint_name] = int(joint_id)
            joint_armatures[joint_name] = self._float_attribute(joint, "armature", default=0.0)

            inertial = self._parse_inertial(child_body)
            if inertial is not None:
                inertia, inertial_placement = inertial
                model.appendBodyToJoint(
                    joint_id,
                    inertia,
                    joint_placement.inverse() * inertial_placement,
                )

            self._append_selected_descendants(
                body=child_body,
                parent_joint_id=joint_id,
                parent_to_body=joint_placement.inverse(),
                model=model,
                joint_ids=joint_ids,
                joint_armatures=joint_armatures,
                appended_fixed_bodies=appended_fixed_bodies,
            )

    def _append_fixed_subtree(
        self,
        body: ET.Element,
        parent_joint_id: int,
        parent_to_body,
        model,
    ) -> None:
        """Rigidly append one complete MJCF body tree at its zero pose."""

        parent_to_current = parent_to_body * self._body_placement(body)
        inertial = self._parse_inertial(body)
        if inertial is not None:
            inertia, inertial_placement = inertial
            model.appendBodyToJoint(
                parent_joint_id,
                inertia,
                parent_to_current * inertial_placement,
            )

        for child_body in body.findall("body"):
            self._append_fixed_subtree(
                body=child_body,
                parent_joint_id=parent_joint_id,
                parent_to_body=parent_to_current,
                model=model,
            )

    def _extract_link_parameters(self) -> Tuple[ArmLinkParameters, ...]:
        parameters = []
        root_inertial = self._parse_inertial_parameters(self._root_body)
        if root_inertial is not None:
            parameters.append(
                ArmLinkParameters(
                    body_name=str(self._root_body.get("name", "<unnamed>")),
                    joint_name=None,
                    joint_type=None,
                    joint_axis=None,
                    body_translation=_ZERO_TRANSLATION.copy(),
                    body_rotation=_IDENTITY_ROTATION.copy(),
                    joint_translation=_ZERO_TRANSLATION.copy(),
                    **root_inertial,
                )
            )

        def collect(body: ET.Element) -> None:
            for child_body in body.findall("body"):
                if not self._subtree_contains_requested_joint(child_body):
                    continue
                selected_joints = [
                    joint
                    for joint in child_body.findall("joint")
                    if joint.get("name") in self.joint_names
                ]
                if selected_joints:
                    joint = selected_joints[0]
                    inertial = self._parse_inertial_parameters(child_body)
                    if inertial is not None:
                        parameters.append(
                            ArmLinkParameters(
                                body_name=str(child_body.get("name", "<unnamed>")),
                                joint_name=str(joint.get("name")),
                                joint_type=joint.get("type", "hinge"),
                                joint_axis=self._vector_attribute(
                                    joint, "axis", default=np.array([0.0, 0.0, 1.0])
                                ),
                                body_translation=self._vector_attribute(
                                    child_body, "pos", default=_ZERO_TRANSLATION
                                ),
                                body_rotation=self._rotation_attribute(child_body),
                                joint_translation=self._vector_attribute(
                                    joint, "pos", default=_ZERO_TRANSLATION
                                ),
                                armature=self._float_attribute(joint, "armature", default=0.0),
                                **inertial,
                            )
                        )
                collect(child_body)

        collect(self._root_body)
        return tuple(parameters)

    def _subtree_contains_requested_joint(self, body: ET.Element) -> bool:
        requested = set(self.joint_names)
        return any(joint.get("name") in requested for joint in body.iter("joint"))

    def _parse_inertial(self, body: ET.Element):
        parameters = self._parse_inertial_parameters(body)
        if parameters is None:
            return None
        inertia = self._pin.Inertia(
            parameters["mass"],
            parameters["center_of_mass"],
            parameters["inertia"],
        )
        # ``parameters['inertia']`` and ``center_of_mass`` have already been
        # expressed in the MuJoCo body frame.  Keep this placement as identity
        # so the inertial-frame rotation is not applied a second time.
        return inertia, self._pin.SE3.Identity()

    def _parse_inertial_parameters(self, body: ET.Element):
        inertial = body.find("inertial")
        if inertial is None:
            return None
        if inertial.get("mass") is None:
            raise ValueError(
                f"Inertial element of body '{body.get('name', '<unnamed>')}' has no mass"
            )

        mass = self._float_attribute(inertial, "mass")
        if mass < 0.0:
            raise ValueError(f"Inertial mass of body '{body.get('name', '<unnamed>')}' must be non-negative")
        center_of_mass = self._vector_attribute(inertial, "pos", default=_ZERO_TRANSLATION)
        inertial_rotation = self._rotation_attribute(inertial)
        if inertial.get("diaginertia") is not None:
            principal = self._parse_floats(inertial.get("diaginertia"), 3, "diaginertia")
            inertia = inertial_rotation @ np.diag(principal) @ inertial_rotation.T
        elif inertial.get("fullinertia") is not None:
            values = self._parse_floats(inertial.get("fullinertia"), 6, "fullinertia")
            inertia_principal_frame = np.array(
                [
                    [values[0], values[3], values[4]],
                    [values[3], values[1], values[5]],
                    [values[4], values[5], values[2]],
                ],
                dtype=np.float64,
            )
            inertia = inertial_rotation @ inertia_principal_frame @ inertial_rotation.T
        else:
            raise ValueError(
                f"Inertial element of body '{body.get('name', '<unnamed>')}' must define "
                "diaginertia or fullinertia"
            )
        return {
            "mass": mass,
            "center_of_mass": center_of_mass,
            "inertia": inertia,
        }

    def _body_placement(self, body: ET.Element):
        return self._pin.SE3(
            self._rotation_attribute(body),
            self._vector_attribute(body, "pos", default=_ZERO_TRANSLATION),
        )

    def _joint_placement(self, joint: ET.Element):
        return self._pin.SE3(
            _IDENTITY_ROTATION,
            self._vector_attribute(joint, "pos", default=_ZERO_TRANSLATION),
        )

    def _joint_model(self, joint: ET.Element):
        joint_type = joint.get("type", "hinge")
        axis = self._vector_attribute(joint, "axis", default=np.array([0.0, 0.0, 1.0]))
        norm = float(np.linalg.norm(axis))
        if norm <= np.finfo(np.float64).eps:
            raise ValueError(f"Joint '{joint.get('name', '<unnamed>')}' has a zero axis")
        axis = axis / norm
        if joint_type == "hinge":
            return self._pin.JointModelRevoluteUnaligned(axis)
        if joint_type == "slide":
            return self._pin.JointModelPrismaticUnaligned(axis)
        raise ValueError(
            f"Joint '{joint.get('name', '<unnamed>')}' has unsupported type '{joint_type}'. "
            "Only hinge and slide arm joints are supported."
        )

    def _rotation_attribute(self, element: Optional[ET.Element]) -> np.ndarray:
        if element is None:
            return _IDENTITY_ROTATION.copy()
        rotations = [
            name
            for name in ("quat", "axisangle", "euler", "xyaxes", "zaxis")
            if element.get(name) is not None
        ]
        if len(rotations) > 1:
            raise ValueError(
                f"Element '{element.tag}' defines multiple orientations: {rotations}"
            )
        if not rotations:
            return _IDENTITY_ROTATION.copy()
        name = rotations[0]
        if name == "quat":
            quat_wxyz = self._parse_floats(element.get(name), 4, name)
            norm = float(np.linalg.norm(quat_wxyz))
            if norm <= np.finfo(np.float64).eps:
                raise ValueError(f"Element '{element.tag}' has a zero quaternion")
            w, x, y, z = quat_wxyz / norm
            return np.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                    [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                    [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )
        if name == "axisangle":
            values = self._parse_floats(element.get(name), 4, name)
            axis = values[:3]
            axis_norm = float(np.linalg.norm(axis))
            if axis_norm <= np.finfo(np.float64).eps:
                return _IDENTITY_ROTATION.copy()
            return self._rotation_from_axis_angle(axis / axis_norm, values[3])
        if name == "euler":
            angles = self._parse_floats(element.get(name), 3, name)
            if self._angle_in_degrees:
                angles = np.deg2rad(angles)
            return self._rotation_from_euler(angles)
        if name == "xyaxes":
            values = self._parse_floats(element.get(name), 6, name)
            x_axis = self._normalized(values[:3], "xyaxes x axis")
            z_axis = self._normalized(np.cross(x_axis, values[3:]), "xyaxes cross product")
            y_axis = np.cross(z_axis, x_axis)
            return np.column_stack((x_axis, y_axis, z_axis))
        z_axis = self._normalized(self._parse_floats(element.get(name), 3, name), "zaxis")
        reference = np.array([1.0, 0.0, 0.0])
        if abs(float(reference @ z_axis)) > 0.99:
            reference = np.array([0.0, 1.0, 0.0])
        x_axis = self._normalized(np.cross(reference, z_axis), "zaxis orthogonal x axis")
        y_axis = np.cross(z_axis, x_axis)
        return np.column_stack((x_axis, y_axis, z_axis))

    def _rotation_from_euler(self, angles: np.ndarray) -> np.ndarray:
        rotation = _IDENTITY_ROTATION.copy()
        for axis_name, angle in zip(self._compiler_eulerseq(), angles):
            axis = {
                "x": np.array([1.0, 0.0, 0.0]),
                "y": np.array([0.0, 1.0, 0.0]),
                "z": np.array([0.0, 0.0, 1.0]),
            }[axis_name.lower()]
            elementary = self._rotation_from_axis_angle(axis, float(angle))
            rotation = elementary @ rotation if axis_name.isupper() else rotation @ elementary
        return rotation

    @staticmethod
    def _rotation_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
        skew = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ],
            dtype=np.float64,
        )
        return _IDENTITY_ROTATION + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)

    def _compiler_eulerseq(self) -> str:
        compiler = self._xml_root.find("compiler")
        sequence = "xyz" if compiler is None else compiler.get("eulerseq", "xyz")
        if len(sequence) != 3 or any(axis.lower() not in "xyz" for axis in sequence):
            raise ValueError(f"Unsupported MuJoCo compiler eulerseq '{sequence}'")
        return sequence

    @staticmethod
    def _normalized(vector: np.ndarray, description: str) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm <= np.finfo(np.float64).eps:
            raise ValueError(f"{description} must not be zero")
        return np.asarray(vector, dtype=np.float64) / norm

    @staticmethod
    def _index_bodies(root: ET.Element) -> Dict[str, ET.Element]:
        bodies: Dict[str, ET.Element] = {}
        for body in root.iter("body"):
            name = body.get("name")
            if name is None:
                continue
            if name in bodies:
                raise ValueError(f"MJCF body name '{name}' is not unique")
            bodies[name] = body
        return bodies

    @staticmethod
    def _compiler_uses_degrees(root: ET.Element) -> bool:
        compiler = root.find("compiler")
        return compiler is not None and compiler.get("angle", "degree") == "degree"

    @staticmethod
    def _parse_floats(value: Optional[str], expected_size: int, attribute: str) -> np.ndarray:
        if value is None:
            raise ValueError(f"Missing required MJCF attribute '{attribute}'")
        values = np.fromstring(value, sep=" ", dtype=np.float64)
        if values.shape != (expected_size,):
            raise ValueError(
                f"MJCF attribute '{attribute}' must contain {expected_size} values, got {values.shape[0]}"
            )
        return values

    @classmethod
    def _vector_attribute(cls, element: ET.Element, name: str, default: np.ndarray) -> np.ndarray:
        value = element.get(name)
        return np.asarray(default, dtype=np.float64).copy() if value is None else cls._parse_floats(value, 3, name)

    @staticmethod
    def _float_attribute(element: ET.Element, name: str, default: Optional[float] = None) -> float:
        value = element.get(name)
        if value is None:
            if default is None:
                raise ValueError(f"Missing required MJCF attribute '{name}'")
            return float(default)
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"MJCF attribute '{name}' must be a scalar, got '{value}'") from exc

    @staticmethod
    def _import_pinocchio():
        try:
            import pinocchio as pin
        except ImportError as exc:
            raise ImportError(
                "Pinocchio is required for arm dynamics. Install the robotics package with "
                "`conda install -c conda-forge pinocchio` in the active environment."
            ) from exc
        required = ("Model", "Inertia", "SE3", "crba", "JointModelRevoluteUnaligned")
        missing = [name for name in required if not hasattr(pin, name)]
        if missing:
            raise ImportError(
                "The imported 'pinocchio' module is not the robotics dynamics library; "
                f"missing API: {', '.join(missing)}. Install Pinocchio from conda-forge."
            )
        return pin


__all__ = ["ArmLinkParameters", "PinocchioArmDynamics"]
