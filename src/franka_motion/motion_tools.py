"""Hai tool của server `motion` (TOOL_CONTRACT §13): `plan_grasp`, `plan_motion`.

Chỉ gửi `ping`, `robot_state`, `plan`, `check_reachable` tới kênh tool của sim daemon (không làm robot động).
Đầu vào là handle `grasps` (pose `panda_hand`, không nhân thêm phép quay nào, §15); đầu ra là handle `plan`.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from franka_motion import contract_rt as rt
from franka_motion.daemon import DaemonClient
from franka_motion.geometry import (
    Gripper,
    approach_class,
    approach_theta_deg,
    ignore_aabb,
    in_workspace,
    lift_pose,
    pregrasp,
)
from franka_motion.handles import daemon_errors, invalid, tcp_of, vec, write_plan
from franka_motion.images import draw_plan, obs_image, png_bytes
from franka_motion.selection import Candidate, GraspPlan, NoFeasiblePlan, StartBlocked, select_grasp

GRIPPER_S, HOLD_S = 1.0, 1.0  # thời lượng ước lượng của đoạn gripper (daemon chờ ổn định ≤ 2 s) và đoạn hold
OPEN_GAP_M = 0.075  # khe nhỏ hơn thế (hoặc lệnh kẹp gần nhất là close) → plan gắp bắt đầu bằng đoạn open
CHECKS = dict.fromkeys(("workspace", "collision_free", "start_matches_robot", "finger_above_table"), True)


@dataclass
class GraspJob:
    """Đầu vào đã kiểm của một lời gọi plan_grasp (chưa gọi daemon)."""

    store: rt.RunStore
    grasps: rt.Handle
    tool: np.ndarray  # (K,4,4) pose panda_hand, đọc nguyên từ tool_poses.npy (§15: không nhân thêm phép quay)
    conf: np.ndarray
    cands: list[dict[str, Any]]
    gripper: Gripper
    box: np.ndarray  # ignore_aabb của advance và lift = hộp của cloud nới 1 cm
    table_z: float
    lift_m: float
    prefer: list[int]
    only: bool
    exclude: list[int]
    avoid: list[np.ndarray]  # T_base_hand_goal của các lần gắp đã hỏng


class MotionTools:
    def __init__(self, env: Mapping[str, str] = os.environ, client: DaemonClient | None = None) -> None:
        self.env = env
        self.client = client or DaemonClient(env.get("FRANKA_SIM_ADDR"))

    # ------------------------------------------------------------------ Planner cho select_grasp
    def plan(self, args: dict) -> dict:
        return self.client.call("plan", {k: v for k, v in args.items() if v is not None}).result

    def check_reachable(self, args: dict) -> dict:
        return self.client.call("check_reachable", {k: v for k, v in args.items() if v is not None}).result

    # ------------------------------------------------------------------ plan_grasp (§13.1)
    def plan_grasp(
        self,
        grasps_id: str,
        prefer: Sequence[int] = (),
        only: bool = False,
        exclude: Sequence[int] = (),
        avoid_exec: Sequence[str] = (),
        lift_m: float = 0.15,
    ) -> rt.ToolOutput:
        job = self._job(grasps_id, list(prefer), only, list(exclude), list(avoid_exec), lift_m)
        with daemon_errors():
            ping = self.client.ping()
            warnings = self._lineage(job.grasps.meta, ping)
            state = self.client.call("robot_state").result
            chosen = self._select(job, ping)
        return self._grasp_plan(job, chosen, ping, state, warnings)

    def _job(self, grasps_id, prefer, only, exclude, avoid_exec, lift_m) -> "GraspJob":
        """Kiểm tham số (INVALID_ARGUMENT), mở kho và handle grasps/cloud: chưa gọi daemon."""
        args = {
            "prefer": prefer,
            "only": only,
            "exclude": exclude,
            "avoid_exec": avoid_exec,
            "lift_m": lift_m,
        }
        invalid(
            rt.param_problems("plan_grasp", {"grasps_id": grasps_id, **args}), "xem miền tham số ở mô tả tool"
        )
        store = rt.RunStore.from_env(self.env)
        grasps = store.open(grasps_id, kind="grasps")
        count = int(grasps.meta["count"])
        bad = sorted({i for i in prefer + exclude if i >= count})
        invalid(
            [f"index {bad} ngoài 0..{count - 1}"] if bad else [], "dùng index trong ảnh của generate_grasps"
        )
        cloud = store.open(grasps.meta["parents"][0], kind="cloud")
        return GraspJob(
            store=store,
            grasps=grasps,
            tool=np.load(grasps.path / "tool_poses.npy"),
            conf=np.load(grasps.path / "confidences.npy"),
            cands=json.loads((grasps.path / "candidates.json").read_text()),
            gripper=Gripper.from_meta(grasps.meta["gripper"]),
            box=ignore_aabb(cloud.meta["bbox_min"], cloud.meta["bbox_max"]),
            table_z=float(grasps.meta["table_z"]),
            lift_m=float(lift_m),
            prefer=prefer,
            only=only,
            exclude=exclude,
            avoid=[self._failed_goal(store, e) for e in avoid_exec],
        )

    @staticmethod
    def _lineage(meta: Mapping[str, Any], ping: rt.Reply) -> list[str]:
        """§9.5: world_id khác → STALE_HANDLE; null → world_unverified;
        seq khác → robot_acted_since_observation."""
        warnings = []
        if meta.get("world_id") is None:
            warnings.append("world_unverified")
        elif meta["world_id"] != ping.world_id:
            raise rt.ToolError(
                rt.ErrorCode.STALE_HANDLE,
                "thế giới đã đổi (reset) từ lúc chụp ảnh tạo ra handle này",
                "quan sát lại từ đầu: capture_observation → detect_objects → ...",
                details={"reason": "world"},
            )
        if meta.get("seq") is not None and meta["seq"] != ping.seq:
            warnings.append("robot_acted_since_observation")
        return warnings

    def _select(self, job: "GraspJob", ping: rt.Reply) -> GraspPlan:
        """Thuật toán chọn §13.1 (video 03); StartBlocked / NoFeasiblePlan thành lỗi có mã và details."""
        try:
            return select_grasp(
                [Candidate(i, job.tool[i], float(job.conf[i])) for i in range(len(job.tool))],
                self,
                gripper=job.gripper,
                table_z=job.table_z,
                workspace=np.asarray(ping.result["workspace"], float),
                ignore_box=job.box,
                lift_m=job.lift_m,
                prefer=job.prefer,
                only=job.only,
                exclude=job.exclude,
                avoid=job.avoid,
            )
        except StartBlocked as e:
            raise rt.ToolError(
                rt.ErrorCode.START_BLOCKED,
                "tư thế hiện tại của robot đang va chạm hoặc quá sát vật cản",
                "set_gripper('open') → plan_motion('retreat') → execute_plan; vẫn kẹt thì dừng",
                details={"blocking_kinds": e.blocking_kinds},
            ) from None
        except NoFeasiblePlan as e:
            raise rt.ToolError(
                rt.ErrorCode.NO_FEASIBLE_PLAN,
                f"không ứng viên nào lập được quỹ đạo gắp ({e.tried} đã thử)",
                "đọc details.rejected: phần lớn unreachable/workspace → vật ngoài tầm; phần lớn va chạm "
                "→ sinh lại grasp hoặc prefer ứng viên khác",
                details=e.details(),
            ) from None

    @staticmethod
    def _segments(job: "GraspJob", chosen: GraspPlan, state: Mapping[str, Any]) -> list[dict[str, Any]]:
        """[open,] approach, advance, close, lift, hold (§13.1); lift mang cùng ignore_aabb với advance."""
        box = vec(job.box)
        need_open = state["gripper_cmd"] == "close" or float(state["finger_gap_m"]) < OPEN_GAP_M
        segs = [{"name": "open", "type": "gripper", "action": "open"}] if need_open else []
        segs += [
            {"name": "approach", "type": "trajectory", "start_contact": "strict", "fingers": "open"},
            {
                "name": "advance",
                "type": "trajectory",
                "fingers": "open",
                "check_advance": True,
                "ignore_aabb": box,
            },
            {"name": "close", "type": "gripper", "action": "close"},
            {"name": "lift", "type": "trajectory", "fingers": "closed", "ignore_aabb": box},
            {"name": "hold", "type": "wait", "seconds": HOLD_S},
        ]
        for s in segs:
            traj = chosen.segments.get(s["name"])
            s["duration_s"] = float(traj["duration_s"]) if traj else s.get("seconds", GRIPPER_S)
        return segs

    def _grasp_plan(self, job, chosen: GraspPlan, ping: rt.Reply, state, warnings) -> rt.ToolOutput:
        """Handle plan (plan.json + seg_<i>_<name>.npz, §15) và ảnh: pre-grasp vàng, grasp xanh lá, TCP lơ."""
        i, traj = chosen.index, chosen.segments
        segs = self._segments(job, chosen, state)
        clearance = [float(t["min_clearance_m"]) for t in traj.values() if t["min_clearance_m"] is not None]
        width = job.cands[i].get("width_m")
        common = {
            "grasp_index": i,
            "selection": chosen.selection,
            "confidence": float(job.conf[i]),
            "flipped": bool(chosen.flipped),
            "approach": approach_class(float(approach_theta_deg(job.tool[i]))),
            "pregrasp_distance_m": float(chosen.pregrasp_distance_m),
            "lift_m": job.lift_m,
            "width_m": None if width is None else float(width),
            "min_clearance_m": min(clearance, default=0.0),
        }
        meta = {
            "plan_kind": "grasp",
            **common,
            "tool_frame": "panda_hand",
            "start_q": vec(traj["approach"]["q"][0]),
            "T_base_hand_goal": np.asarray(chosen.T_hand_goal, float).tolist(),
            "checks": CHECKS,
            **{k: job.grasps.meta.get(k) for k in rt.LINEAGE_KEYS},
            "plan_seq": ping.seq,
        }
        h = write_plan(job.store, parents=[job.grasps.id], segments=segs, trajs=traj, meta=meta)
        rgb, cam = obs_image(job.store, job.grasps.id)
        image = draw_plan(
            rgb,
            cam,
            pregrasp=pregrasp(chosen.T_hand_goal, chosen.pregrasp_distance_m),
            grasp=chosen.T_hand_goal,
            path=np.concatenate([np.asarray(traj[n]["tcp_xyz"]) for n in ("approach", "advance", "lift")]),
            finger_end_m=job.gripper.finger_end_m,
            label=str(i),
        )
        data = {
            "plan_id": h.id,
            "grasps_id": job.grasps.id,
            "plan_kind": "grasp",
            **common,
            "segments": [{k: s[k] for k in ("name", "type", "duration_s")} for s in segs],
            "duration_s": h.meta["duration_s"],
            "tried": int(chosen.tried),
            "rejected": {k: int(v) for k, v in chosen.rejected.items()},
            "checks": CHECKS,
            "warnings": warnings,
        }
        return rt.ToolOutput(data, [png_bytes(image)])

    @staticmethod
    def _failed_goal(store: rt.RunStore, exec_id: str) -> np.ndarray:
        """T_base_hand_goal của plan gắp cha của một exec đã hỏng (avoid_exec)."""
        ex = store.open(exec_id, kind="exec")
        if ex.meta.get("exec_kind") != "plan" or ex.meta.get("plan_kind") != "grasp":
            invalid(
                [f"{exec_id} không phải exec của plan gắp"], "chỉ đưa exec_id của execute_plan với plan gắp"
            )
        return np.asarray(store.open(ex.meta["parents"][0], kind="plan").meta["T_base_hand_goal"], float)

    # ------------------------------------------------------------------ plan_motion (§13.2)
    def plan_motion(self, target: str, back_m: float = 0.10) -> rt.ToolOutput:
        invalid(
            rt.param_problems("plan_motion", {"target": target, "back_m": back_m}), "target: home | retreat"
        )
        store = rt.RunStore.from_env(self.env)
        with daemon_errors():
            ping = self.client.ping()
            table_z = float(ping.result["table_z"])
            hand = np.asarray(self.client.call("robot_state").result["T_base_hand"], float)
            warnings: list[str] = []
            if target == "retreat":
                chain = self._retreat(hand, table_z, back_m)
            else:
                chain = self._home(hand, table_z, back_m, warnings)
        tcp = np.concatenate([np.asarray(p["tcp_xyz"]) for _, p, _ in chain])
        if not in_workspace(tcp, np.asarray(ping.result["workspace"], float)):
            raise no_plan("WORKSPACE", "quỹ đạo đưa TCP ra ngoài vùng làm việc")
        segs = [
            {"name": n, "type": "trajectory", "start_contact": c, "duration_s": float(p["duration_s"])}
            for n, p, c in chain
        ]
        clearance = [float(p["min_clearance_m"]) for _, p, _ in chain if p["min_clearance_m"] is not None]
        meta = {
            "plan_kind": "move",
            "target": target,
            "tool_frame": "panda_hand",
            "start_q": vec(chain[0][1]["q"][0]),
            "T_base_hand_goal": np.asarray(chain[-1][1]["T_base_hand_end"], float).tolist(),
            "min_clearance_m": min(clearance, default=0.0),
            "table_z": table_z,
            "world_id": ping.world_id,
            "seq": ping.seq,
            "plan_seq": ping.seq,
        }
        h = write_plan(store, parents=[], segments=segs, trajs={n: p for n, p, _ in chain}, meta=meta)
        data = {
            "plan_id": h.id,
            "plan_kind": "move",
            "target": target,
            "segments": [{k: s[k] for k in ("name", "type", "duration_s")} for s in segs],
            "duration_s": h.meta["duration_s"],
            "min_clearance_m": meta["min_clearance_m"],
            "warnings": warnings,
        }
        return rt.ToolOutput(data, [])

    def _home(self, hand: np.ndarray, table_z: float, back_m: float, warnings: list[str]) -> list:
        """Đoạn home từ khớp thật; daemon trả START_IN_COLLISION → chèn retreat (retreat_inserted)."""
        home = self.plan({"mode": "free", "named": "home"})
        chain = []
        if home["status"] == "START_IN_COLLISION":
            chain = self._retreat(hand, table_z, back_m)
            home = self.plan({"mode": "free", "named": "home", "start_q": chain[-1][1]["end_q"]})
            warnings.append("retreat_inserted")
        if home["status"] != "SUCCESS":
            raise no_plan(home["status"], "không lập được đường về home")
        return [*chain, ("home", home, "strict")]

    def _retreat(self, hand: np.ndarray, table_z: float, back_m: float) -> list[tuple[str, dict, str]]:
        """back_out: lùi back_m theo −Z tay, `escape`; rise: lên tới TCP cao hơn bàn 0,25 m (bỏ nếu đã
        cao hơn, hoặc nếu không lập được: chuỗi chỉ còn back_out).
        back_out hỏng → một đoạn rise duy nhất với `escape`."""
        out = self.plan({"mode": "line", "poses": pregrasp(hand, back_m)[None], "start_contact": "escape"})
        if out["status"] == "SUCCESS":
            end = np.asarray(out["T_base_hand_end"], float)
            dz = table_z + RISE_ABOVE_TABLE_M - tcp_of(end)[2]
            chain = [("back_out", out, "escape")]
            if dz > 1e-3:
                rise = self.plan({"mode": "line", "poses": lift_pose(end, dz)[None], "start_q": out["end_q"]})
                if rise["status"] == "SUCCESS":
                    chain.append(("rise", rise, "strict"))
            return chain
        dz = max(table_z + RISE_ABOVE_TABLE_M - tcp_of(hand)[2], 0.02)
        rise = self.plan({"mode": "line", "poses": lift_pose(hand, dz)[None], "start_contact": "escape"})
        if rise["status"] == "START_IN_COLLISION":
            raise rt.ToolError(
                rt.ErrorCode.START_BLOCKED,
                "tay kẹt: cả cách thoát (escape) cũng va chạm ở tư thế hiện tại",
                "dừng, trả lời khong_nhat_duoc: cần người vận hành",
                details={"blocking_kinds": sorted({b["kind"] for b in rise["blocking"]})},
            )
        if rise["status"] != "SUCCESS":
            raise no_plan(rise["status"], "không lập được đường lùi")
        return [("rise", rise, "escape")]


RISE_ABOVE_TABLE_M = 0.25  # retreat: lên tới khi TCP cao hơn bàn 0,25 m


def no_plan(status: str, message: str) -> rt.ToolError:
    return rt.ToolError(
        rt.ErrorCode.NO_FEASIBLE_PLAN,
        f"{message} ({status})",
        "thử plan_motion('retreat') trước, hoặc back_m khác; vẫn hỏng thì dừng và báo người vận hành",
        details={"status": status},
    )
