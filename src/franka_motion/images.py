"""Ảnh trả cho Claude (TOOL_CONTRACT §9.6): tay kẹp và đường TCP chiếu lên ảnh quan sát, vòng tròn ở TCP."""

import io
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from franka_motion import contract_rt as rt

YELLOW, GREEN, CYAN = (255, 220, 0), (0, 230, 0), (0, 220, 255)


def png_bytes(rgb: np.ndarray) -> bytes:
    """PNG đúng cỡ ảnh quan sát (640×480)."""
    img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
    if img.size != rt.IMAGE_SIZE:
        img = img.resize(rt.IMAGE_SIZE)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def obs_image(store: rt.RunStore, handle_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Ảnh và camera.json của `obs` tổ tiên."""
    obs = store.ancestor(handle_id, "obs")
    rgb = np.asarray(Image.open(obs.path / "rgb.png").convert("RGB"))
    return rgb, json.loads((obs.path / "camera.json").read_text())


def project(points: np.ndarray, cam: Mapping[str, Any]) -> np.ndarray:
    """Điểm base (N,3) → pixel (N,2) theo OpenCV; điểm sau camera thành NaN."""
    K, T = np.asarray(cam["K"], float), np.asarray(cam["T_base_cam"], float)
    c = (np.asarray(points, float).reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.column_stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]])
    uv[c[:, 2] <= 0] = np.nan
    return uv


def gripper_lines(T_hand: np.ndarray, finger_end_m: float, opening_m: float = 0.08) -> list[np.ndarray]:
    """Chạc trong khung panda_hand: cán (z 0 → 0,066), lòng tay dọc trục khép Y, hai ngón tới mút ngón."""
    y, palm = opening_m / 2, 0.066
    local = [
        [[0, 0, 0], [0, 0, palm]],
        [[0, -y, palm], [0, y, palm]],
        [[0, -y, palm], [0, -y, finger_end_m]],
        [[0, y, palm], [0, y, finger_end_m]],
    ]
    T = np.asarray(T_hand, float)
    return [np.asarray(seg, float) @ T[:3, :3].T + T[:3, 3] for seg in local]


def _line(draw: ImageDraw.ImageDraw, uv: np.ndarray, color: tuple, width: int = 3) -> None:
    uv = uv[np.isfinite(uv).all(axis=1)]
    if len(uv) > 1:
        draw.line([tuple(map(float, p)) for p in uv], fill=color, width=width)


def draw_plan(
    rgb: np.ndarray,
    cam: Mapping[str, Any],
    *,
    pregrasp: np.ndarray,
    grasp: np.ndarray,
    path: np.ndarray,
    finger_end_m: float,
    label: str,
) -> np.ndarray:
    """Tay ở pre-grasp (vàng), ở grasp (xanh lá), đường TCP (xanh lơ), số index cạnh TCP."""
    img = Image.fromarray(np.ascontiguousarray(rgb)).copy()
    draw = ImageDraw.Draw(img)
    _line(draw, project(path, cam), CYAN, 2)
    for T, color in ((pregrasp, YELLOW), (grasp, GREEN)):
        for seg in gripper_lines(T, finger_end_m):
            _line(draw, project(seg, cam), color)
    tip = project((np.asarray(grasp) @ [0, 0, finger_end_m, 1.0])[:3], cam)[0]
    if np.isfinite(tip).all():
        font = ImageFont.load_default(size=16)
        draw.text((float(tip[0]) + 6, float(tip[1]) - 10), label, fill=GREEN, font=font)
    return np.asarray(img)


def mark_tcp(rgb: np.ndarray, cam: Mapping[str, Any], tcp: np.ndarray) -> np.ndarray:
    """Vòng tròn xanh lơ quanh TCP."""
    img = Image.fromarray(np.ascontiguousarray(rgb)).copy()
    uv = project(np.asarray(tcp, float), cam)[0]
    if np.isfinite(uv).all():
        u, v = float(uv[0]), float(uv[1])
        ImageDraw.Draw(img).ellipse([u - 10, v - 10, u + 10, v + 10], outline=CYAN, width=3)
    return np.asarray(img)
