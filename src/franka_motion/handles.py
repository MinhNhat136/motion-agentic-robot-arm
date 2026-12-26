"""Phần dùng chung của hai server: lỗi có mã (§9.3), ghi/đọc handle `plan` và `exec` (§15)."""

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

from franka_motion import contract_rt as rt
from franka_motion.daemon import DaemonRpcError, DaemonUnavailable


def invalid(problems: Sequence[str], hint: str) -> None:
    if problems:
        raise rt.ToolError(rt.ErrorCode.INVALID_ARGUMENT, "; ".join(problems), hint)


def unavailable(message: str) -> rt.ToolError:
    return rt.ToolError(
        rt.ErrorCode.BACKEND_UNAVAILABLE,
        message,
        "người vận hành cần bật sim daemon (sim/notes/daemon_rpc.md §0); gọi robot_state trước khi thử lại",
        details={"backend": "sim_daemon"},
    )


@contextmanager
def daemon_errors() -> Iterator[None]:
    """Lỗi daemon khi thế giới CHƯA đổi: im lặng / EXPIRED → BACKEND_UNAVAILABLE; lỗi RPC khác → INTERNAL."""
    try:
        yield
    except DaemonUnavailable as e:
        raise unavailable(str(e)) from None
    except DaemonRpcError as e:
        if e.code == "EXPIRED":  # daemon bận tới quá deadline, không chạy gì
            raise unavailable(f"sim daemon bận: {e}") from None
        raise rt.ToolError(rt.ErrorCode.INTERNAL, f"daemon trả lỗi tầng RPC: {e}") from None
    except rt.WireError as e:
        raise rt.ToolError(rt.ErrorCode.INTERNAL, f"trả lời của daemon sai giao thức: {e}") from None


def write_plan(
    store: rt.RunStore,
    *,
    parents: list[str],
    segments: list[dict[str, Any]],
    trajs: Mapping[str, Mapping[str, Any]],
    meta: dict[str, Any],
) -> rt.Handle:
    """plan.json + một `seg_<i>_<name>.npz` mỗi đoạn trajectory (t, q, qd, tcp_xyz, float64, 60 Hz)."""
    segments = [dict(s) for s in segments]
    with store.create(
        "plan", created_by="motion", parents=parents, frame_id=rt.ROBOT_BASE_FRAME, **meta
    ) as h:
        for i, s in enumerate(segments):
            if s["type"] == "trajectory":
                s["file"] = f"seg_{i}_{s['name']}.npz"
                tr = trajs[s["name"]]
                arrays = {k: np.asarray(tr[k], dtype=np.float64) for k in ("t", "q", "qd", "tcp_xyz")}
                np.savez(h.path / s["file"], **arrays)
        (h.path / "plan.json").write_text(json.dumps({"segments": segments}))
        h.meta["segments"] = [s["name"] for s in segments]
        h.meta["duration_s"] = float(sum(s["duration_s"] for s in segments))
    return h


def tcp_of(T: Any, tcp_offset_m: float = rt.GRIPPERS["franka_panda"]["tcp_offset_m"]) -> np.ndarray:
    return (np.asarray(T, float) @ [0.0, 0.0, tcp_offset_m, 1.0])[:3]


def vec(x: Any) -> list[float]:
    return [float(v) for v in np.asarray(x, float).ravel()]


# ---------------------------------------------------------------- execution (§14, §15)
TRAJECTORY_ARGS = ("ignore_aabb", "start_contact", "fingers", "check_advance")  # khóa đoạn được gửi run_plan


def run_plan_segments(plan: rt.Handle) -> list[dict[str, Any]]:
    """Đoạn của plan.json thành args `run_plan` (daemon_rpc §3.7), chỉ những khóa giao thức cho phép."""
    out = []
    for s in json.loads((plan.path / "plan.json").read_text())["segments"]:
        seg: dict[str, Any] = {"name": s["name"], "type": s["type"]}
        if s["type"] == "trajectory":
            z = np.load(plan.path / s["file"])
            seg |= {"t": z["t"], "q": z["q"], "qd": z["qd"]}
            seg |= {k: s[k] for k in TRAJECTORY_ARGS if s.get(k) is not None}
            if "ignore_aabb" in seg:
                seg["ignore_aabb"] = np.asarray(seg["ignore_aabb"], float)
        elif s["type"] == "gripper":
            seg["action"] = s["action"]
        else:
            seg["seconds"] = float(s["seconds"])
        out.append(seg)
    return out


def count_attempts(store: rt.RunStore) -> int:
    """Lần thử gắp của lần chạy: handle exec của plan gắp mà đoạn close đã bắt đầu (§14.1, Q25)."""
    n = 0
    for d in store.root.glob("exec_*"):
        meta = d / "meta.json"
        if meta.is_file():
            m = json.loads(meta.read_text())
            n += (
                m.get("exec_kind") == "plan"
                and m.get("plan_kind") == "grasp"
                and bool(m.get("close_started"))
            )
    return n


def write_exec(
    store: rt.RunStore,
    *,
    parents: list[str],
    meta: dict[str, Any],
    data: dict[str, Any],
    png: bytes | None = None,
) -> str:
    """Handle exec: result.json (trọn `data` đã trả) và after.png (ảnh đã trả, nếu có)."""
    with store.create(
        "exec", created_by="execution", parents=parents, frame_id=rt.ROBOT_BASE_FRAME, **meta
    ) as h:
        (h.path / "result.json").write_text(json.dumps(data | {"exec_id": h.id}, ensure_ascii=False))
        if png is not None:
            (h.path / "after.png").write_bytes(png)
    return h.id
