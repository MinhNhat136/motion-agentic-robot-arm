"""Bốn tool của server `execution` (TOOL_CONTRACT §14): nơi duy nhất làm robot chuyển động.

`execute_plan` gửi MỘT lời gọi `run_plan` (nguyên khối). Luật §9.2: daemon từ chối trước khi động →
`ok: false` (`STALE_HANDLE`, `UNSAFE_PLAN`); lệnh đã gửi → luôn `ok: true`, kể cả khi mất trả lời
(`stop_reason = "backend_lost"`).
"""

import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from franka_motion import contract_rt as rt
from franka_motion.daemon import DaemonClient, DaemonLost, DaemonRpcError
from franka_motion.handles import (
    count_attempts,
    daemon_errors,
    invalid,
    run_plan_segments,
    tcp_of,
    vec,
    write_exec,
)
from franka_motion.images import mark_tcp, png_bytes

STALE = {"REJECTED_STALE_WORLD": "world", "REJECTED_STALE_SEQ": "seq", "REJECTED_STALE_START": "start"}
UNSAFE = {"REJECTED_COLLISION": "collision", "REJECTED_WORKSPACE": "workspace"}
EXEC_SEGMENT_KEYS = (
    "name",
    "started",
    "completed",
    "duration_s",
    "max_track_err_m",
    "final_pos_err_m",
    "gap_end_m",
)
UNKNOWN_OUTCOME = (
    "INTERNAL",
)  # lỗi RPC sau khi đã gửi lệnh động: không biết robot đã động chưa → như backend_lost


def grasp_check(
    segs: Mapping[str, Mapping[str, Any]], expected_width_m: float | None
) -> dict[str, Any] | None:
    """Bằng chứng số §14.1, chỉ khi đoạn `close` đã hoàn tất; giá trị null khi đoạn tương ứng chưa chạy."""
    close = segs.get("close")
    if not close or not close["completed"]:
        return None

    def gap(name: str) -> float | None:
        s = segs.get(name)
        return None if not s or not s["started"] or s["gap_end_m"] is None else float(s["gap_end_m"])

    g_close, g_lift, g_hold = gap("close"), gap("lift"), gap("hold")
    lift = segs.get("lift")
    lifted = lift is not None and lift["started"]
    lo, hi = rt.HOLDING_GAP_M
    return {
        "gap_after_close_m": g_close,
        "gap_after_lift_m": g_lift,
        "gap_after_hold_m": g_hold,
        "slip_m": None if g_close is None or g_hold is None else g_close - g_hold,
        "tcp_lift_m": float(lift["tcp_xyz_end"][2] - close["tcp_xyz_end"][2]) if lifted else None,
        "expected_width_m": expected_width_m,
        "gap_vs_expected_m": None
        if g_hold is None or expected_width_m is None
        else g_hold - expected_width_m,
        "holding": g_hold is not None and lo < g_hold < hi,
    }


class ExecutionTools:
    def __init__(self, env: Mapping[str, str] = os.environ, client: DaemonClient | None = None) -> None:
        self.env = env
        self.client = client or DaemonClient(env.get("FRANKA_SIM_ADDR"))

    # ------------------------------------------------------------------ execute_plan (§14.1)
    def execute_plan(self, plan_id: str, speed: float = 0.5) -> rt.ToolOutput:
        invalid(rt.param_problems("execute_plan", {"plan_id": plan_id, "speed": speed}), "speed ∈ (0; 1]")
        store = rt.RunStore.from_env(self.env)
        plan = store.open(plan_id, kind="plan")
        kind = plan.meta["plan_kind"]
        attempts = self._attempts(store, kind)
        segments = run_plan_segments(plan)
        world = plan.meta.get("world_id")
        warnings = [] if world is not None else ["world_unverified"]
        args = {
            "segments": segments,
            "speed": float(speed),
            "expect_world_id": world,
            "expect_seq": plan.meta.get("plan_seq"),
            "after_capture": "table_cam",
        }
        with daemon_errors():
            ping = self.client.ping()  # hỏng ở đây: chưa gửi gì → BACKEND_UNAVAILABLE
            base = {"exec_kind": "plan", "plan_kind": kind, "speed": float(speed), "world_id": ping.world_id}
            base["seq_before"] = ping.seq
            reply = self._send(args)
        if reply is None:  # đã gửi, không có trả lời: robot có thể đã động
            may_close = kind == "grasp" and any(s.get("action") == "close" for s in segments)
            return self._lost(store, plan, base, warnings, may_close, attempts)
        r = reply.result
        self._raise_if_rejected(r, segments)
        segs = {s["name"]: s for s in r["segments"]}
        close_started = bool(segs.get("close") and segs["close"]["started"])
        attempt = attempts + 1 if kind == "grasp" and close_started else None
        check = grasp_check(segs, plan.meta.get("width_m")) if kind == "grasp" else None
        if check and check["slip_m"] is not None and check["slip_m"] > rt.SLIP_WARN_M:
            warnings.append("slip_detected")
        tcp = tcp_of(r["T_base_hand"])
        gripper = {"gap_m": float(r["finger_gap_m"]), "holding": bool(r["holding"])}
        data = {
            "plan_id": plan.id,
            "plan_kind": kind,
            "completed": r["status"] == "COMPLETED",
            "stopped_at": r["stopped_at"],
            "stop_reason": r["stop_reason"],
            "segments": [{k: s[k] for k in EXEC_SEGMENT_KEYS} for s in r["segments"]],
            "gripper": gripper,
            "tcp_xyz": vec(tcp),
            "tcp_height_m": float(tcp[2] - float(plan.meta["table_z"])),
            "attempt": attempt,
            "grasp_check": check,
            "warnings": warnings,
        }
        after = r["after"] or self.client.call("capture", {"camera": "table_cam"}).result
        png = png_bytes(mark_tcp(np.asarray(after["rgb"]), after, tcp))
        meta = base | {
            "completed": data["completed"],
            "stopped_at": data["stopped_at"],
            "stop_reason": data["stop_reason"],
            **gripper,
            "attempt": attempt,
            "close_started": close_started,
            "seq_after": reply.seq,
        }
        exec_id = write_exec(store, parents=[plan.id], meta=meta, data=data, png=png)
        return rt.ToolOutput({"exec_id": exec_id, **data}, [png])

    @staticmethod
    def _attempts(store: rt.RunStore, kind: str) -> int:
        """Số lần thử gắp đã có trong lần chạy (đếm từ kho); lần thứ 4 → ATTEMPT_LIMIT, robot đứng yên."""
        attempts = count_attempts(store)
        if kind == "grasp" and attempts >= rt.MAX_ATTEMPTS:
            raise rt.ToolError(
                rt.ErrorCode.ATTEMPT_LIMIT,
                f"đã có {attempts} lần thử gắp trong lần chạy này (tối đa {rt.MAX_ATTEMPTS})",
                "dừng, trả lời khong_nhat_duoc",
                details={"attempts": attempts},
            )
        return attempts

    def _send(self, args: dict[str, Any]) -> rt.Reply | None:
        """Một lời gọi run_plan. None = đã gửi mà không biết kết cục (im lặng, hoặc daemon lỗi INTERNAL)."""
        try:
            return self.client.send_motion("run_plan", args)
        except DaemonLost:
            return None
        except DaemonRpcError as e:
            if e.code in UNKNOWN_OUTCOME:
                return None
            raise  # daemon từ chối ở tầng RPC trước khi chạy (BAD_ARGS, EXPIRED, ...): thế giới không đổi

    @staticmethod
    def _raise_if_rejected(r: Mapping[str, Any], segments: list[dict[str, Any]]) -> None:
        """REJECTED_* của run_plan: robot không động, seq không đổi → lỗi có mã (§14.1)."""
        if r["status"] in STALE:
            raise rt.ToolError(
                rt.ErrorCode.STALE_HANDLE,
                "plan đã hết hạn: thế giới, seq hoặc khớp của robot đã đổi từ lúc lập; robot không động",
                "reason = seq/start: plan_grasp lại từ cùng grasps_id; reason = world: quan sát lại từ đầu",
                details={"reason": STALE[r["status"]]},
            )
        if r["status"] in UNSAFE:
            i = r["rejected_segment"]
            raise rt.ToolError(
                rt.ErrorCode.UNSAFE_PLAN,
                "daemon kiểm lại plan trong thế giới hiện tại và từ chối; robot không động",
                "thế giới đã đổi từ lúc lập: quan sát lại từ đầu",
                details={
                    "segment": segments[i]["name"] if i is not None else "?",
                    "check": UNSAFE[r["status"]],
                    "blocking_kinds": sorted({b["kind"] for b in r["blocking"]}),
                },
            )

    @staticmethod
    def _lost(
        store: rt.RunStore, plan: rt.Handle, base: dict, warnings: list[str], may_close: bool, attempts: int
    ) -> rt.ToolOutput:
        """Đã gửi run_plan, không có trả lời: ok: true, kết cục chưa biết, 0 ảnh, vẫn tạo handle exec (§14.1).
        Plan gắp có đoạn close thì tính là một lần thử (robot có thể đã đóng kẹp), để không vượt 3 lần."""
        attempt = attempts + 1 if may_close else None
        data = {
            "plan_id": plan.id,
            "plan_kind": base["plan_kind"],
            "completed": False,
            "stopped_at": None,
            "stop_reason": "backend_lost",
            "segments": [],
            "gripper": None,
            "tcp_xyz": None,
            "tcp_height_m": None,
            "attempt": attempt,
            "grasp_check": None,
            "warnings": warnings,
        }
        meta = base | {
            "completed": False,
            "stopped_at": None,
            "stop_reason": "backend_lost",
            "gap_m": None,
            "holding": None,
            "attempt": attempt,
            "close_started": may_close,
            "seq_after": None,
        }
        exec_id = write_exec(store, parents=[plan.id], meta=meta, data=data)
        return rt.ToolOutput({"exec_id": exec_id, **data}, [])

    # ------------------------------------------------------------------ check_grasp (§14.2)
    def check_grasp(self, hold_s: float = 1.0, camera: str = "table_cam") -> rt.ToolOutput:
        invalid(rt.param_problems("check_grasp", {"hold_s": hold_s, "camera": camera}), "hold_s ∈ (0; 5]")
        store = rt.RunStore.from_env(self.env)
        with daemon_errors():
            ping = self.client.ping()
            before = self.client.call("robot_state").result
            self.client.call("wait", {"seconds": float(hold_s)})
            after = self.client.call("robot_state")
            shot = self.client.call("capture", {"camera": camera}).result
        s = after.result
        tcp = np.asarray(s["tcp_xyz"], float)
        data = {
            "holding": bool(s["holding"]),
            "gap_m": float(s["finger_gap_m"]),
            "gap_change_m": float(s["finger_gap_m"]) - float(before["finger_gap_m"]),
            "tcp_xyz": vec(tcp),
            "tcp_height_m": float(tcp[2] - float(ping.result["table_z"])),
            "camera": camera,
        }
        png = png_bytes(mark_tcp(np.asarray(shot["rgb"]), shot, tcp))
        meta = {
            "exec_kind": "check",
            "plan_kind": None,
            "completed": True,
            "stopped_at": None,
            "stop_reason": None,
            "speed": None,
            "gap_m": data["gap_m"],
            "holding": data["holding"],
            "attempt": None,
            "close_started": False,
            "world_id": after.world_id,
            "seq_before": ping.seq,
            "seq_after": after.seq,
        }
        exec_id = write_exec(store, parents=[], meta=meta, data=data, png=png)
        return rt.ToolOutput({"exec_id": exec_id, **data}, [png])

    # ------------------------------------------------------------------ set_gripper (§14.3)
    def set_gripper(self, action: str) -> rt.ToolOutput:
        invalid(rt.param_problems("set_gripper", {"action": action}), "action: open | close")
        store = rt.RunStore.from_env(self.env)
        with daemon_errors():
            ping = self.client.ping()
            try:
                reply = self.client.send_motion("gripper", {"action": action})
                gap, holding, seq_after = (
                    float(reply.result["gap_m"]),
                    bool(reply.result["holding"]),
                    reply.seq,
                )
            except DaemonLost:  # đã gửi: ok: true, chưa biết kết cục (§9.2, §14.3)
                gap, holding, seq_after = None, None, None
        data = {"action": action, "gap_m": gap, "holding": holding}
        meta = {
            "exec_kind": "gripper",
            "plan_kind": None,
            "completed": gap is not None,
            "stopped_at": None,
            "stop_reason": None if gap is not None else "backend_lost",
            "speed": None,
            "gap_m": gap,
            "holding": holding,
            "attempt": None,
            "close_started": False,
            "world_id": ping.world_id,
            "seq_before": ping.seq,
            "seq_after": seq_after,
        }
        exec_id = write_exec(store, parents=[], meta=meta, data=data)
        return rt.ToolOutput({"exec_id": exec_id, **data}, [])

    # ------------------------------------------------------------------ robot_state (§14.4)
    def robot_state(self) -> rt.ToolOutput:
        rt.RunStore.from_env(self.env)  # thiếu FRANKA_RUN_DIR → BACKEND_UNAVAILABLE như mọi tool
        with daemon_errors():
            ping = self.client.ping()
            s = self.client.call("robot_state").result
        tcp = np.asarray(s["tcp_xyz"], float)
        data = {
            "tcp_xyz": vec(tcp),
            "tcp_height_m": float(tcp[2] - float(ping.result["table_z"])),
            "gripper": {"gap_m": float(s["finger_gap_m"]), "holding": bool(s["holding"])},
            "at_home": bool(s["at_home"]),
            "world_id": ping.world_id,
            "seq": ping.seq,
        }
        return rt.ToolOutput(data, [])
