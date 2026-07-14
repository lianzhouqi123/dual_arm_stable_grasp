"""Generate a MuJoCo lunar heightfield and replace a robot XML's plane ground.

Run from the repository root (or any directory):

    python developsuit/arenas/generate_lunar_heightfield_xml.py

The source XML is never changed.  The generated XML, height image, and lunar
albedo texture are written to ``assets/robots/lunar_terrain`` by default.  The
script updates the generated XML's relative mesh directory so the original STL
assets still load.
"""

from __future__ import annotations

import math
import os
import random
import struct
import zlib
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]  # 项目根目录

# Robot XML and generated files.
INPUT_XML_PATH = REPO_ROOT / "developsuit/assets/robots/mobile_robot.xml"  # 输入的机器人 MuJoCo XML
LUNAR_TERRAIN_DIR = REPO_ROOT / "developsuit/assets/robots/lunar_terrain"  # 月面场景生成文件夹
OUTPUT_XML_PATH = LUNAR_TERRAIN_DIR / "mobile_robot_lunar_terrain.xml"  # 输出的月面机器人 XML
HEIGHTFIELD_IMAGE_PATH = LUNAR_TERRAIN_DIR / "mobile_robot_lunar_heightfield.png"  # 输出的高度场灰度图
ALBEDO_IMAGE_PATH = LUNAR_TERRAIN_DIR / "mobile_robot_lunar_albedo.png"  # 输出的月壤颜色贴图

# The existing plane geom to replace.  Its name is intentionally retained in
# the output XML, so code that looks up "work_plane" keeps working.
GROUND_GEOM_NAME = "work_plane"  # 待替换的原平面 geom 名称
HEIGHTFIELD_NAME = "lunar_heightfield"  # 新高度场 asset 名称
LUNAR_TEXTURE_NAME = "tex_lunar_terrain"  # 新月壤颜色贴图 asset 名称
LUNAR_MATERIAL_NAME = "mat_lunar_terrain"  # 新月面材质 asset 名称
FLAT_CONTACT_GEOM_NAME = "flat_contact_plane"  # 仅供运行时切换碰撞的隐藏平面 geom 名称
FLAT_CONTACT_RGBA = "0 0 0 0"  # 隐藏平面接触层的透明颜色

# Heightfield geometry.  The first two values are half-widths in metres;
# MuJoCo therefore covers [-HALF_SIZE_X, HALF_SIZE_X] x [-HALF_SIZE_Y,
# HALF_SIZE_Y].  ELEVATION_RANGE is the peak-to-peak terrain height.
HEIGHTFIELD_HALF_SIZE_X = 5.0  # 场地 x 方向半尺寸，单位 m
HEIGHTFIELD_HALF_SIZE_Y = 8.0  # 场地 y 方向半尺寸，单位 m
HEIGHTFIELD_RESOLUTION = 0.025  # 地形网格最大间距，约为 0.4 m 底盘宽度的 1/8，单位 m
HEIGHTFIELD_ROWS = math.ceil(2.0 * HEIGHTFIELD_HALF_SIZE_Y / HEIGHTFIELD_RESOLUTION) + 1  # 由 y 向分辨率自动计算采样行数
HEIGHTFIELD_COLS = math.ceil(2.0 * HEIGHTFIELD_HALF_SIZE_X / HEIGHTFIELD_RESOLUTION) + 1  # 由 x 向分辨率自动计算采样列数
ELEVATION_RANGE = 0.3  # 地形峰谷总高差，单位 m
HEIGHTFIELD_BASE_DEPTH = 0.30  # 高度场表面以下的碰撞体厚度，单位 m
TERRAIN_SURFACE_REFERENCE_Z = 0.0  # 地形平均高度相对原平面的 z 偏移，单位 m

# Lunar-surface appearance.  The seed makes the generated terrain repeatable.
RANDOM_SEED = 20260711  # 随机种子，保证月面地形可复现
MACRO_WAVES = 10  # 大尺度起伏波的数量
MEDIUM_WAVES = 24  # 中尺度粗糙波的数量
CRATER_COUNT = 26  # 随机生成的陨石坑数量
CRATER_RADIUS_RANGE = (0.30, 1.20)  # 陨石坑半径范围，单位 m
CRATER_DEPTH_RANGE = (0.45, 1.1)  # 陨石坑相对深度系数范围
SPAWN_FLAT_CENTERS_XY = [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]  # 两台移动机器人初始基座的 xy 圆心坐标，单位 m
SPAWN_FLAT_RADIUS = 0.40  # 每个圆心附近保持平坦的起始区域半径，单位 m
SPAWN_FLAT_BLEND_RADIUS_MULTIPLIER = 1.8  # 平坦区向月面地形平滑过渡的外半径倍率

# Procedural albedo texture.  This texture changes rendering only; it is not
# used by the hfield collision geometry, so its resolution can stay moderate.
ALBEDO_RESOLUTION = 0.05  # 颜色贴图像素间距，单位 m；减小可提高视觉细节但增加生成时间和显存
ALBEDO_ROWS = math.ceil(2.0 * HEIGHTFIELD_HALF_SIZE_Y / ALBEDO_RESOLUTION) + 1  # 由 y 向贴图分辨率自动计算像素行数
ALBEDO_COLS = math.ceil(2.0 * HEIGHTFIELD_HALF_SIZE_X / ALBEDO_RESOLUTION) + 1  # 由 x 向贴图分辨率自动计算像素列数
ALBEDO_BASE_RGB = (0.39, 0.37, 0.32)  # 月壤基础反照率颜色，RGB 取值范围 [0, 1]
ALBEDO_MACRO_SCALE = 3.5  # 大尺度反照率变化空间尺度，单位 m
ALBEDO_MEDIUM_SCALE = 0.55  # 中尺度月壤斑驳空间尺度，单位 m
ALBEDO_GRAIN_SCALE = 0.09  # 细颗粒纹理空间尺度，单位 m
ALBEDO_MACRO_STRENGTH = 0.10  # 大尺度亮暗变化强度
ALBEDO_MEDIUM_STRENGTH = 0.055  # 中尺度亮暗变化强度
ALBEDO_GRAIN_STRENGTH = 0.025  # 细颗粒亮暗变化强度
ALBEDO_CRATER_RIM_BRIGHTNESS = 0.075  # 陨石坑边缘相对增亮强度
ALBEDO_CRATER_FLOOR_DARKENING = 0.060  # 陨石坑底部相对变暗强度
ALBEDO_BOULDER_COUNT = 45  # 颜色贴图中稀疏亮色碎石斑点数量
ALBEDO_BOULDER_RADIUS_RANGE = (0.015, 0.045)  # 亮色碎石斑点半径范围，单位 m
ALBEDO_BOULDER_BRIGHTNESS_RANGE = (0.05, 0.14)  # 亮色碎石斑点相对增亮范围

# Contact and material settings for the replacement geom/material.
TERRAIN_FRICTION = "1.0 0.05 0.001"  # MuJoCo 滑动、扭转和滚动摩擦参数
TERRAIN_RGBA = "1 1 1 1"  # 贴图材质颜色倍率；白色表示不额外改变颜色贴图
TERRAIN_SPECULAR = "0.02"  # 月壤材质镜面反射强度，较低以保持干燥粗糙外观
TERRAIN_SHININESS = "0.1"  # 月壤材质高光集中度，较低以避免塑料质感


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    """Return a cubic blend from zero at edge0 to one at edge1."""
    if value <= edge0:
        return 0.0
    if value >= edge1:
        return 1.0
    t = (value - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def _nearest_spawn_flat_distance(x: float, y: float) -> float:
    """Return distance to the nearest configured flat-region center."""
    if not SPAWN_FLAT_CENTERS_XY:
        return math.inf
    return min(math.hypot(x - center_x, y - center_y) for center_x, center_y in SPAWN_FLAT_CENTERS_XY)


def _spawn_flat_blend(x: float, y: float) -> float:
    """Return zero on any flat circle and one away from all of them."""
    if SPAWN_FLAT_RADIUS <= 0.0:
        raise ValueError("SPAWN_FLAT_RADIUS must be positive.")
    if SPAWN_FLAT_BLEND_RADIUS_MULTIPLIER <= 1.0:
        raise ValueError("SPAWN_FLAT_BLEND_RADIUS_MULTIPLIER must be greater than 1.")
    return _smoothstep(
        SPAWN_FLAT_RADIUS,
        SPAWN_FLAT_RADIUS * SPAWN_FLAT_BLEND_RADIUS_MULTIPLIER,
        _nearest_spawn_flat_distance(x, y),
    )


def _make_lunar_features() -> tuple[
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Build deterministic terrain features shared by height and color maps."""
    rng = random.Random(RANDOM_SEED)

    waves: list[tuple[float, float, float, float]] = []
    for count, wavelength_range, amplitude_range in (
        (MACRO_WAVES, (3.0, 9.0), (0.45, 1.0)),
        (MEDIUM_WAVES, (0.55, 2.6), (0.04, 0.22)),
    ):
        for _ in range(count):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            wavelength = rng.uniform(*wavelength_range)
            amplitude = rng.uniform(*amplitude_range)
            waves.append(
                (
                    amplitude,
                    (2.0 * math.pi / wavelength) * math.cos(angle),
                    (2.0 * math.pi / wavelength) * math.sin(angle),
                    rng.uniform(0.0, 2.0 * math.pi),
                )
            )

    craters = [
        (
            rng.uniform(-HEIGHTFIELD_HALF_SIZE_X, HEIGHTFIELD_HALF_SIZE_X),
            rng.uniform(-HEIGHTFIELD_HALF_SIZE_Y, HEIGHTFIELD_HALF_SIZE_Y),
            rng.uniform(*CRATER_RADIUS_RANGE),
            rng.uniform(*CRATER_DEPTH_RANGE),
        )
        for _ in range(CRATER_COUNT)
    ]
    return waves, craters


def make_lunar_heightmap(
    features: tuple[
        list[tuple[float, float, float, float]],
        list[tuple[float, float, float, float]],
    ]
    | None = None,
) -> list[bytearray]:
    """Create a smooth, repeatable height map with waves and crater rims.

    The returned values are 8-bit samples in [0, 255].  They are centred at
    128 before writing, so the terrain near its reference level remains close
    to z=0 after the hfield geom receives its vertical offset.
    """
    waves, craters = _make_lunar_features() if features is None else features

    heights: list[list[float]] = []
    max_abs_height = 0.0
    for row in range(HEIGHTFIELD_ROWS):
        y = -HEIGHTFIELD_HALF_SIZE_Y + (
            2.0 * HEIGHTFIELD_HALF_SIZE_Y * row / (HEIGHTFIELD_ROWS - 1)
        )
        height_row: list[float] = []
        for col in range(HEIGHTFIELD_COLS):
            x = -HEIGHTFIELD_HALF_SIZE_X + (
                2.0 * HEIGHTFIELD_HALF_SIZE_X * col / (HEIGHTFIELD_COLS - 1)
            )
            height = sum(
                amplitude * math.sin(kx * x + ky * y + phase)
                for amplitude, kx, ky, phase in waves
            )

            for crater_x, crater_y, radius, depth in craters:
                distance = math.hypot(x - crater_x, y - crater_y)
                bowl = math.exp(-0.5 * (distance / radius) ** 2)
                rim = math.exp(
                    -0.5 * ((distance - 0.92 * radius) / (0.20 * radius)) ** 2
                )
                height += depth * (-bowl + 0.17 * rim)

            # Keep a level circle at every configured robot spawn position,
            # with a smooth blend back into the surrounding lunar terrain.
            height *= _spawn_flat_blend(x, y)
            height_row.append(height)
            max_abs_height = max(max_abs_height, abs(height))
        heights.append(height_row)

    if max_abs_height == 0.0:
        raise RuntimeError("The heightfield contains no elevation variation.")

    return [
        bytearray(
            round(255.0 * max(0.0, min(1.0, 0.5 + 0.5 * height / max_abs_height)))
            for height in height_row
        )
        for height_row in heights
    ]


def _grid_coordinate(index: int, count: int, half_size: float) -> float:
    return -half_size + 2.0 * half_size * index / (count - 1)


def _lattice_noise(ix: int, iy: int, seed: int) -> float:
    """Return deterministic value noise in [-1, 1] without extra packages."""
    value = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    value = (value ^ (value >> 13)) * 1274126177 & 0xFFFFFFFF
    value ^= value >> 16
    return 2.0 * (value / 0xFFFFFFFF) - 1.0


def _value_noise(x: float, y: float, scale: float, seed: int) -> float:
    """Smooth, non-periodic 2D value noise at the requested world scale."""
    scaled_x = x / scale
    scaled_y = y / scale
    ix = math.floor(scaled_x)
    iy = math.floor(scaled_y)
    tx = _smoothstep(0.0, 1.0, scaled_x - ix)
    ty = _smoothstep(0.0, 1.0, scaled_y - iy)
    v00 = _lattice_noise(ix, iy, seed)
    v10 = _lattice_noise(ix + 1, iy, seed)
    v01 = _lattice_noise(ix, iy + 1, seed)
    v11 = _lattice_noise(ix + 1, iy + 1, seed)
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * (
        (1.0 - tx) * v01 + tx * v11
    )


def _make_albedo_boulders() -> list[tuple[float, float, float, float]]:
    """Create sparse bright flecks while keeping the spawn patch visually calm."""
    rng = random.Random(RANDOM_SEED + 137)
    boulders: list[tuple[float, float, float, float]] = []
    while len(boulders) < ALBEDO_BOULDER_COUNT:
        x = rng.uniform(-HEIGHTFIELD_HALF_SIZE_X, HEIGHTFIELD_HALF_SIZE_X)
        y = rng.uniform(-HEIGHTFIELD_HALF_SIZE_Y, HEIGHTFIELD_HALF_SIZE_Y)
        if _nearest_spawn_flat_distance(x, y) < SPAWN_FLAT_RADIUS * 1.2:
            continue
        boulders.append(
            (
                x,
                y,
                rng.uniform(*ALBEDO_BOULDER_RADIUS_RANGE),
                rng.uniform(*ALBEDO_BOULDER_BRIGHTNESS_RANGE),
            )
        )
    return boulders


def make_lunar_albedo(
    features: tuple[
        list[tuple[float, float, float, float]],
        list[tuple[float, float, float, float]],
    ],
) -> list[bytearray]:
    """Create an RGB lunar-regolith texture correlated with the crater geometry."""
    _, craters = features
    boulders = _make_albedo_boulders()
    pixels: list[bytearray] = []
    for row in range(ALBEDO_ROWS):
        y = _grid_coordinate(row, ALBEDO_ROWS, HEIGHTFIELD_HALF_SIZE_Y)
        pixel_row = bytearray()
        for col in range(ALBEDO_COLS):
            x = _grid_coordinate(col, ALBEDO_COLS, HEIGHTFIELD_HALF_SIZE_X)
            terrain_blend = _spawn_flat_blend(x, y)
            brightness = (
                ALBEDO_MACRO_STRENGTH
                * _value_noise(x, y, ALBEDO_MACRO_SCALE, RANDOM_SEED + 11)
                + ALBEDO_MEDIUM_STRENGTH
                * _value_noise(x, y, ALBEDO_MEDIUM_SCALE, RANDOM_SEED + 23)
                + ALBEDO_GRAIN_STRENGTH
                * _value_noise(x, y, ALBEDO_GRAIN_SCALE, RANDOM_SEED + 47)
            )
            brightness *= 0.35 + 0.65 * terrain_blend

            for crater_x, crater_y, radius, depth in craters:
                distance = math.hypot(x - crater_x, y - crater_y)
                bowl = math.exp(-0.5 * (distance / (0.78 * radius)) ** 2)
                rim = math.exp(
                    -0.5 * ((distance - 0.94 * radius) / (0.18 * radius)) ** 2
                )
                depth_scale = min(1.25, depth)
                brightness += terrain_blend * depth_scale * (
                    ALBEDO_CRATER_RIM_BRIGHTNESS * rim
                    - ALBEDO_CRATER_FLOOR_DARKENING * bowl
                )

            for boulder_x, boulder_y, radius, boulder_brightness in boulders:
                squared_distance = (x - boulder_x) ** 2 + (y - boulder_y) ** 2
                if squared_distance < radius**2:
                    brightness += boulder_brightness * (1.0 - squared_distance / radius**2) ** 2

            for channel in ALBEDO_BASE_RGB:
                pixel_row.append(round(255.0 * max(0.0, min(1.0, channel * (1.0 + brightness)))))
        pixels.append(pixel_row)
    return pixels


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + chunk_type
        + payload
        + struct.pack(">I", zlib.crc32(chunk_type + payload) & 0xFFFFFFFF)
    )


def write_grayscale_png(image_path: Path, pixels: Iterable[bytearray]) -> None:
    """Write a dependency-free, 8-bit grayscale PNG for MuJoCo's hfield."""
    rows = list(pixels)
    if len(rows) != HEIGHTFIELD_ROWS or any(len(row) != HEIGHTFIELD_COLS for row in rows):
        raise ValueError("Heightmap dimensions do not match HEIGHTFIELD_ROWS/COLS.")

    scanlines = b"".join(b"\x00" + bytes(row) for row in rows)
    header = struct.pack(">IIBBBBB", HEIGHTFIELD_COLS, HEIGHTFIELD_ROWS, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header)
    png += _png_chunk(b"IDAT", zlib.compress(scanlines, level=9))
    png += _png_chunk(b"IEND", b"")

    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(png)


def write_rgb_png(image_path: Path, pixels: Iterable[bytearray]) -> None:
    """Write a dependency-free, 8-bit RGB PNG for the lunar albedo texture."""
    rows = list(pixels)
    expected_row_length = 3 * ALBEDO_COLS
    if len(rows) != ALBEDO_ROWS or any(len(row) != expected_row_length for row in rows):
        raise ValueError("Albedo dimensions do not match ALBEDO_ROWS/COLS.")

    scanlines = b"".join(b"\x00" + bytes(row) for row in rows)
    header = struct.pack(">IIBBBBB", ALBEDO_COLS, ALBEDO_ROWS, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header)
    png += _png_chunk(b"IDAT", zlib.compress(scanlines, level=9))
    png += _png_chunk(b"IEND", b"")

    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(png)


def _find_ground_geom(root: ET.Element) -> tuple[ET.Element, int, ET.Element]:
    for parent in root.iter():
        for index, child in enumerate(list(parent)):
            if child.tag == "geom" and child.get("name") == GROUND_GEOM_NAME:
                if child.get("type") != "plane":
                    raise ValueError(
                        f'Geom "{GROUND_GEOM_NAME}" exists but is not a plane '
                        f'(type={child.get("type")!r}).'
                    )
                return parent, index, child
    raise ValueError(f'No plane geom named "{GROUND_GEOM_NAME}" was found.')


def _require_unique_asset_name(asset: ET.Element, name: str) -> None:
    if any(element.get("name") == name for element in asset):
        raise ValueError(
            f'Asset name "{name}" already exists. Choose a different generated asset name.'
        )


def _parse_position(value: str | None) -> list[float]:
    if value is None:
        return [0.0, 0.0, 0.0]
    values = value.split()
    if len(values) != 3:
        raise ValueError(f'Expected a three-value geom pos, got {value!r}.')
    return [float(item) for item in values]


def _rewrite_meshdir_for_output(
    root: ET.Element, input_xml_dir: Path, output_xml_dir: Path
) -> None:
    """Preserve the source XML's mesh location after changing XML directories."""
    compiler = root.find("compiler")
    if compiler is None:
        return

    meshdir = compiler.get("meshdir")
    if not meshdir or Path(meshdir).is_absolute():
        return

    source_mesh_dir = (input_xml_dir / meshdir).resolve()
    compiler.set(
        "meshdir", os.path.relpath(source_mesh_dir, output_xml_dir).replace(os.sep, "/")
    )


def _hfield_file_reference(image_path: Path, root: ET.Element, output_xml_dir: Path) -> str:
    """Return an hfield file path resolved correctly with the compiler meshdir.

    MuJoCo resolves this hfield asset's ``file`` through ``compiler.meshdir``.
    The generated terrain XML uses ``meshdir=\"../meshes\"`` for its robot STL
    assets, so the height image must step back from that directory into
    ``lunar_terrain`` rather than being written as a same-directory filename.
    """
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir") if compiler is not None else None
    if meshdir:
        base_dir = Path(meshdir) if Path(meshdir).is_absolute() else output_xml_dir / meshdir
    else:
        base_dir = output_xml_dir
    return os.path.relpath(image_path, base_dir.resolve()).replace(os.sep, "/")


def _texture_file_reference(image_path: Path, root: ET.Element, output_xml_dir: Path) -> str:
    """Return a texture path compatible with an optional compiler texturedir."""
    compiler = root.find("compiler")
    texturedir = compiler.get("texturedir") if compiler is not None else None
    if not texturedir:
        # With no texturedir, use the known-good hfield-relative form.  It also
        # resolves to this output directory when a loader uses the XML path.
        return _hfield_file_reference(image_path, root, output_xml_dir)
    base_dir = Path(texturedir) if Path(texturedir).is_absolute() else output_xml_dir / texturedir
    return os.path.relpath(image_path, base_dir.resolve()).replace(os.sep, "/")


def replace_plane_with_heightfield() -> tuple[Path, Path, Path]:
    """Build terrain images, update a copy of INPUT_XML_PATH, and save all outputs."""
    input_path = INPUT_XML_PATH.resolve()
    output_path = OUTPUT_XML_PATH.resolve()
    image_path = HEIGHTFIELD_IMAGE_PATH.resolve()
    albedo_path = ALBEDO_IMAGE_PATH.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input XML does not exist: {input_path}")
    if input_path == output_path:
        raise ValueError("OUTPUT_XML_PATH must differ from INPUT_XML_PATH.")

    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(input_path, parser=parser)
    root = tree.getroot()
    if root.tag != "mujoco":
        raise ValueError(f"Expected a <mujoco> root element, got <{root.tag}>.")
    _rewrite_meshdir_for_output(root, input_path.parent, output_path.parent)

    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(0, asset)
    _require_unique_asset_name(asset, HEIGHTFIELD_NAME)
    _require_unique_asset_name(asset, LUNAR_TEXTURE_NAME)
    _require_unique_asset_name(asset, LUNAR_MATERIAL_NAME)

    parent, index, plane_geom = _find_ground_geom(root)
    plane_pos = _parse_position(plane_geom.get("pos"))
    terrain_pos = (
        plane_pos[0],
        plane_pos[1],
        plane_pos[2] + TERRAIN_SURFACE_REFERENCE_Z - ELEVATION_RANGE / 2.0,
    )

    relative_image_path = _hfield_file_reference(image_path, root, output_path.parent)
    relative_albedo_path = _texture_file_reference(albedo_path, root, output_path.parent)
    ET.SubElement(
        asset,
        "hfield",
        {
            "name": HEIGHTFIELD_NAME,
            "file": relative_image_path,
            "size": (
                f"{HEIGHTFIELD_HALF_SIZE_X:g} {HEIGHTFIELD_HALF_SIZE_Y:g} "
                f"{ELEVATION_RANGE:g} {HEIGHTFIELD_BASE_DEPTH:g}"
            ),
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": LUNAR_TEXTURE_NAME,
            "type": "2d",
            "file": relative_albedo_path,
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": LUNAR_MATERIAL_NAME,
            "texture": LUNAR_TEXTURE_NAME,
            "rgba": TERRAIN_RGBA,
            "specular": TERRAIN_SPECULAR,
            "shininess": TERRAIN_SHININESS,
        },
    )

    replacement_attrib = dict(plane_geom.attrib)
    replacement_attrib.pop("size", None)
    replacement_attrib.pop("material", None)
    replacement_attrib.pop("type", None)
    replacement_attrib.pop("hfield", None)
    replacement_attrib.update(
        {
            "type": "hfield",
            "hfield": HEIGHTFIELD_NAME,
            "material": LUNAR_MATERIAL_NAME,
            "pos": "{:.8g} {:.8g} {:.8g}".format(*terrain_pos),
            "friction": TERRAIN_FRICTION,
        }
    )
    flat_contact_attrib = dict(plane_geom.attrib)
    flat_contact_attrib.pop("hfield", None)
    flat_contact_attrib.update(
        {
            "name": FLAT_CONTACT_GEOM_NAME,
            "type": "plane",
            "contype": "0",
            "conaffinity": "0",
            "rgba": FLAT_CONTACT_RGBA,
        }
    )
    parent.remove(plane_geom)
    parent.insert(index, ET.Element("geom", replacement_attrib))
    parent.insert(index + 1, ET.Element("geom", flat_contact_attrib))

    # Generate images before writing the XML so it never points at a missing
    # hfield or texture file after a successful run.
    features = _make_lunar_features()
    write_grayscale_png(image_path, make_lunar_heightmap(features))
    write_rgb_png(albedo_path, make_lunar_albedo(features))
    ET.indent(tree, space="    ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)

    # Re-parse the emitted XML to catch malformed output independently of any
    # MuJoCo installation.
    ET.parse(output_path)
    return output_path, image_path, albedo_path


def main() -> None:
    output_path, image_path, albedo_path = replace_plane_with_heightfield()
    print(f"Generated lunar terrain XML: {output_path}")
    print(f"Generated heightfield image: {image_path}")
    print(f"Generated lunar albedo texture: {albedo_path}")


if __name__ == "__main__":
    main()
