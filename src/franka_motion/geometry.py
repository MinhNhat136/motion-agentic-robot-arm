"""Hình học pre-grasp và kiểm an toàn lúc lập của plan_grasp (TOOL_CONTRACT §13.1, daemon_rpc §3.4.2).

Mọi pose là pose `panda_hand` trong base (`tool_poses.npy`), +Z tay là hướng tiến; hằng số tay kẹp đọc từ
`meta.gripper` của handle `grasps` (hợp đồng §15), không viết cứng.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from franka_motion import contract_rt as rt

PREGRASP_DISTANCES = (0.10, 0.15, 0.07)  # m, thử theo đúng thứ tự này
RZ180 = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True)
class Gripper:
    tcp_offset_m: float
    finger_end_m: float
    symmetric: bool

    @classmethod
    def from_meta(cls, gripper: Mapping[str, Any]) -> "Gripper":
        if gripper["tool_frame"] != "panda_hand":
            raise ValueError(f"tool_frame phải là panda_hand, nhận {gripper['tool_frame']!r}")
        return cls(float(gripper["tcp_offset_m"]), float(gripper["finger_end_m"]), bool(gripper["symmetric"]))


def pregrasp(T_hand: np.ndarray, d: float) -> np.ndarray:
    """Lùi d theo −Z của tay: T_hand @ Trans(0, 0, −d)."""
    back = np.eye(4)
    back[2, 3] = -d
    return np.asarray(T_hand) @ back


def flipped(T_hand: np.ndarray) -> np.ndarray:
    """Bản lật 180° quanh trục tiến của tay: cùng TCP, cùng hướng tiến, cổ tay quay nửa vòng."""
    return np.asarray(T_hand) @ RZ180


def point_on_axis(T_hand: np.ndarray, z: float) -> np.ndarray:
    """Điểm [0, 0, z] của khung tay trong base (TCP: z = tcp_offset_m; mút ngón: z = finger_end_m)."""
    T = np.asarray(T_hand)
    return T[..., :3, 3] + z * T[..., :3, 2]


def approach_theta_deg(T_hand: np.ndarray) -> np.ndarray:
    """θ = góc giữa +Z của tay (hướng tiến) và −Z của base."""
    return np.degrees(np.arccos(np.clip(-np.asarray(T_hand)[..., 2, 2], -1.0, 1.0)))


def approach_class(theta_deg: float) -> str:
    if theta_deg <= 30:
        return "top"
    if theta_deg < 60:
        return "oblique"
    return "side" if theta_deg <= 105 else "below"


FINGER_ABOVE_TABLE_M = 0.003
IGNORE_PAD_M = 0.01


def lift_pose(T_hand: np.ndarray, lift_m: float) -> np.ndarray:
    """Nhấc thẳng lift_m theo +Z của base, giữ hướng."""
    T = np.array(T_hand, dtype=float)
    T[2, 3] += lift_m
    return T


def in_workspace(points: np.ndarray, box: np.ndarray) -> bool:
    """Mọi điểm (N,3) nằm trong hộp [xmin, ymin, zmin, xmax, ymax, zmax] (kể cả biên)."""
    p, b = np.atleast_2d(points), np.asarray(box, dtype=float)
    return bool(np.all((p >= b[:3]) & (p <= b[3:])))


def finger_above_table(T_hand: np.ndarray, gripper: Gripper, table_z: float) -> bool:
    return bool(point_on_axis(T_hand, gripper.finger_end_m)[2] >= table_z + FINGER_ABOVE_TABLE_M - 1e-12)


def ignore_aabb(bbox_min, bbox_max, pad: float = IGNORE_PAD_M) -> np.ndarray:
    """Hộp của cloud nới `pad` mỗi phía: dùng cho cả đoạn advance và lift."""
    return np.concatenate([np.asarray(bbox_min, float) - pad, np.asarray(bbox_max, float) + pad])


def static_problems(
    T_hand: np.ndarray, gripper: Gripper, table_z: float, workspace: np.ndarray, d: float, lift_m: float
) -> list[str]:
    """Kiểm trước khi gọi planner (khác rỗng → loại, đếm vào rejected.workspace)."""
    problems = []
    if approach_class(float(approach_theta_deg(T_hand))) == "below":
        problems.append("hướng tiến từ dưới lên")
    if not finger_above_table(T_hand, gripper, table_z):
        problems.append("mút ngón dưới mặt bàn + 3 mm")
    for name, T in (
        ("pre-grasp", pregrasp(T_hand, d)),
        ("grasp", T_hand),
        ("nhấc", lift_pose(T_hand, lift_m)),
    ):
        if not in_workspace(point_on_axis(T, gripper.tcp_offset_m), workspace):
            problems.append(f"TCP ở {name} ngoài vùng làm việc")
    return problems


AVOID_TCP_M, AVOID_ANGLE_DEG = 0.02, 20.0


def near_failed(T_cand: np.ndarray, T_failed: np.ndarray, gripper: Gripper) -> bool:
    """Gần một grasp đã hỏng: TCP cách < 2 cm VÀ trục tiến lệch < 20° (bất biến với bản lật 180°)."""
    tcp = point_on_axis(T_cand, gripper.tcp_offset_m) - point_on_axis(T_failed, gripper.tcp_offset_m)
    cos = float(np.clip(np.asarray(T_cand)[:3, 2] @ np.asarray(T_failed)[:3, 2], -1.0, 1.0))
    return bool(np.linalg.norm(tcp) < AVOID_TCP_M and np.degrees(np.arccos(cos)) < AVOID_ANGLE_DEG)


def finger_boxes(T_hand: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Sáu hộp ngón khi kẹp mở, trong base: (tâm, R (cột = trục hộp), nửa cạnh).

    Bao lồi bậc thang đo từ mesh, 3 hộp mỗi ngón, lấy từ `rt.finger_box_parts()` (daemon_rpc §3.4.2,
    QUYET_DINH Q32, 0.2.4), không viết lại hằng số ở đây."""
    T = np.asarray(T_hand, dtype=float)
    return [((T @ np.append(c, 1.0))[:3], T[:3, :3].copy(), half) for c, half in rt.finger_box_parts()]


def obb_overlaps_aabb(center: np.ndarray, R: np.ndarray, half: np.ndarray, aabb: np.ndarray) -> bool:
    """Định lý trục tách: 3 trục base, 3 trục hộp, 9 tích có hướng. Chạm biên tính là giao."""
    lo, hi = np.asarray(aabb[:3], float), np.asarray(aabb[3:], float)
    t, e = np.asarray(center, float) - (lo + hi) / 2, (hi - lo) / 2
    axes = [*np.eye(3), *R.T] + [np.cross(a, b) for a in np.eye(3) for b in R.T]
    for axis in axes:
        if np.linalg.norm(axis) < 1e-9:
            continue
        reach = np.abs(axis) @ e + np.abs(R.T @ axis) @ half
        if abs(t @ axis) > reach + 1e-12:
            return False
    return True
