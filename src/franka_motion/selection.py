"""Thuật toán chọn grasp của plan_grasp (TOOL_CONTRACT §13.1), tách khỏi daemon.

`planner` có hai hàm `plan(args)` và `check_reachable(args)` trả `result` của verb cùng tên (daemon_rpc §3.4,
§3.5).

Thứ tự lồng như `sim/spikes/d_run.py::plan_pick` (bản tìm được plan ở 58/59 lần thử, derisk_graspgenx.md §6):
`prefer` trước, từng cái một; rồi d ngoài, nhóm 8 ứng viên trong, tối đa 3 lần goalset mỗi nhóm.
Goalset KHÔNG theo thứ tự tin cậy: ứng viên được chọn là `target_index` daemon trả, không bao giờ "cái đầu".
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from franka_motion import contract_rt as rt
from franka_motion.geometry import (
    PREGRASP_DISTANCES,
    Gripper,
    flipped,
    in_workspace,
    lift_pose,
    near_failed,
    pregrasp,
    static_problems,
)

GROUP_SIZE, GOALSET_TRIES, MAX_DIAGNOSED = 8, 3, 32
_REASON_KEY = {"UNREACHABLE": "unreachable", "IN_COLLISION": "in_collision", "TOO_CLOSE": "too_close"}


def one_per_pose(verb: str, reasons: Sequence[str], k: int) -> Sequence[str]:
    """`reasons` của plan/check_reachable có đúng K mục, mục i cho pose i (daemon_rpc §3.4, §3.5, QUYET_DINH
    Q35). Sai độ dài là lỗi giao thức của daemon: không đoán ghép lý do với ứng viên."""
    if len(reasons) != k:
        raise rt.WireError(f"{verb}: reasons có {len(reasons)} mục cho {k} pose (daemon_rpc §3.4, Q35)")
    return reasons


class Planner(Protocol):
    def plan(self, args: dict) -> dict: ...
    def check_reachable(self, args: dict) -> dict: ...


@dataclass(frozen=True)
class Candidate:
    index: int
    T_hand: np.ndarray  # tool_poses[index]: pose panda_hand trong base
    confidence: float


@dataclass
class GraspPlan:
    index: int
    flipped: bool
    selection: str  # preferred | goalset
    pregrasp_distance_m: float
    T_hand_goal: np.ndarray  # đúng tool_poses[index] hoặc bản lật của nó
    segments: dict[str, dict]  # approach, advance, lift: result của verb plan
    tried: int
    rejected: dict[str, int] = field(default_factory=dict)


class StartBlocked(Exception):
    def __init__(self, blocking_kinds: list[str]) -> None:
        super().__init__(f"tư thế hiện tại va chạm ({blocking_kinds})")
        self.blocking_kinds = blocking_kinds


class NoFeasiblePlan(Exception):
    def __init__(self, tried: int, rejected: dict[str, int], blocking_kinds: dict[str, int]) -> None:
        super().__init__(f"không ứng viên nào lập được: tried = {tried}, rejected = {rejected}")
        self.tried, self.rejected, self.blocking_kinds = tried, rejected, blocking_kinds

    def details(self) -> dict[str, Any]:
        return {"tried": self.tried, "rejected": self.rejected, "blocking_kinds": self.blocking_kinds}


def select_grasp(
    candidates: Sequence[Candidate],
    planner: Planner,
    *,
    gripper: Gripper,
    table_z: float,
    workspace: np.ndarray,
    ignore_box: np.ndarray,
    lift_m: float = 0.15,
    prefer: Sequence[int] = (),
    only: bool = False,
    exclude: Sequence[int] = (),
    avoid: Sequence[np.ndarray] = (),
) -> GraspPlan:
    return _Search(candidates, planner, gripper, table_z, workspace, ignore_box, lift_m).run(
        prefer, only, exclude, avoid
    )


class _Search:
    def __init__(self, candidates, planner, gripper, table_z, workspace, ignore_box, lift_m) -> None:
        self.candidates, self.planner, self.gripper = list(candidates), planner, gripper
        self.table_z, self.workspace, self.lift_m = table_z, np.asarray(workspace, float), lift_m
        self.ignore_box = np.asarray(ignore_box, float)
        self.reason: dict[int, str] = {}  # lý do loại gần nhất của mỗi ứng viên
        self.tried: set[int] = set()
        self.rejected = dict.fromkeys(rt.REJECTED_KEYS, 0)

    # ------------------------------------------------------------------ một ứng viên, một biến thể
    def variants(self, c: Candidate) -> list[tuple[Candidate, bool]]:
        return [(c, False), (c, True)] if self.gripper.symmetric else [(c, False)]

    @staticmethod
    def pose(c: Candidate, flip: bool) -> np.ndarray:
        return flipped(c.T_hand) if flip else np.asarray(c.T_hand, float)

    def statically_ok(self, c: Candidate, d: float) -> bool:
        if static_problems(c.T_hand, self.gripper, self.table_z, self.workspace, d, self.lift_m):
            self.reason.setdefault(c.index, "workspace")
            return False
        return True

    def goalset(self, entries: list[tuple[Candidate, bool]], d: float):
        """Goalset tới pre-grasp của mọi biến thể trong `entries`; trả ((ứng viên, lật), result) hoặc None."""
        self.tried.update(c.index for c, _ in entries)
        poses = np.stack([pregrasp(self.pose(c, f), d) for c, f in entries])
        r = self.planner.plan(
            {"mode": "free", "poses": poses, "start_q": None, "ignore_aabb": None, "start_contact": "strict",
             "fingers": "open", "clearance": "default", "diagnose": True}
        )  # fmt: skip
        if r["status"] == "START_IN_COLLISION":  # xuất phát từ khớp thật: dừng ngay
            raise StartBlocked(sorted({b["kind"] for b in r["blocking"]}))
        if r["status"] != "SUCCESS":
            self.note_reasons(entries, r["reasons"])
            return None
        return entries[r["target_index"]], r

    def note_reasons(self, entries, reasons: list[str]) -> None:
        by_index: dict[int, set[str]] = {}
        for (c, _), why in zip(entries, one_per_pose("plan", reasons, len(entries)), strict=True):
            by_index.setdefault(c.index, set()).add(why)
        for index, whys in by_index.items():
            for why in ("IN_COLLISION", "TOO_CLOSE", "UNREACHABLE"):
                if why in whys:
                    self.reason[index] = _REASON_KEY[why]
                    break

    def finish(self, c: Candidate, flip: bool, d: float, approach: dict, selection: str) -> GraspPlan | None:
        """Sau goalset: advance, lift cho đúng ứng viên đó; mọi mẫu của ba đoạn trong vùng làm việc."""
        T = self.pose(c, flip)
        line = {"mode": "line", "ignore_aabb": self.ignore_box, "start_contact": "strict"}
        advance = self.planner.plan(
            {**line, "poses": T[None], "start_q": approach["end_q"], "fingers": "open"}
        )
        if advance["status"] != "SUCCESS":  # kể cả START_IN_COLLISION: khớp giả định, chỉ loại ứng viên này
            self.reason[c.index] = "advance_blocked"
            return None
        up = lift_pose(advance["T_base_hand_end"], self.lift_m)
        lift = self.planner.plan(
            {**line, "poses": up[None], "start_q": advance["end_q"], "fingers": "closed"}
        )
        if lift["status"] != "SUCCESS":
            self.reason[c.index] = "lift_blocked"
            return None
        segments = {"approach": approach, "advance": advance, "lift": lift}
        if not all(in_workspace(s["tcp_xyz"], self.workspace) for s in segments.values()):
            self.reason[c.index] = "workspace"
            return None
        self.reason.pop(c.index, None)
        return GraspPlan(c.index, flip, selection, d, T, segments, len(self.tried))

    # ------------------------------------------------------------------ hai giai đoạn
    def groups(self, rest: list[Candidate]) -> GraspPlan | None:
        """d ngoài, nhóm 8 ứng viên (16 pose kể cả bản lật) trong; tối đa 3 lần goalset mỗi nhóm."""
        for d in PREGRASP_DISTANCES:
            ok = [c for c in rest if self.statically_ok(c, d)]
            for g in range(0, len(ok), GROUP_SIZE):
                group = [v for c in ok[g : g + GROUP_SIZE] for v in self.variants(c)]
                for _ in range(GOALSET_TRIES):
                    hit = self.goalset(group, d) if group else None
                    if hit is None:
                        break
                    (c, flip), approach = hit
                    if plan := self.finish(c, flip, d, approach, "goalset"):
                        return plan
                    group = [(x, f) for x, f in group if x.index != c.index]
        return None

    def preferred(self, pool: list[Candidate], prefer: Sequence[int]) -> GraspPlan | None:
        """Từng cái một, đúng thứ tự: goalset K = 2 (gốc + lật) cho pre-grasp, rồi advance, lift."""
        by_index = {c.index: c for c in pool}
        for i in dict.fromkeys(prefer):
            c = by_index.get(i)
            for d in PREGRASP_DISTANCES if c else ():
                if self.statically_ok(c, d) and (hit := self.goalset(self.variants(c), d)):
                    (c, flip), approach = hit
                    if plan := self.finish(c, flip, d, approach, "preferred"):
                        return plan
        return None

    def make_pool(self, exclude: Sequence[int], avoid: Sequence[np.ndarray]) -> list[Candidate]:
        pool = []
        for c in self.candidates:
            if c.index in exclude:
                self.rejected["excluded"] += 1
            elif any(near_failed(c.T_hand, T, self.gripper) for T in avoid):
                self.rejected["avoided"] += 1
            else:
                pool.append(c)
        return pool

    def run(self, prefer, only, exclude, avoid) -> GraspPlan:
        pool = self.make_pool(exclude, avoid)
        plan = self.preferred(pool, prefer)
        if plan is None and not only:  # bước 3: còn lại theo TIN CẬY (handle view_closing: index ≠ tin cậy)
            rest = sorted(
                (c for c in pool if c.index not in set(prefer)), key=lambda c: (-c.confidence, c.index)
            )
            plan = self.groups(rest)
        if plan is None:
            raise self.fail(pool)
        plan.tried, plan.rejected = len(self.tried), self.counts(pool, plan.index)
        return plan

    def counts(self, pool: list[Candidate], chosen: int | None = None) -> dict[str, int]:
        rejected = dict(self.rejected)
        for c in pool:
            if c.index != chosen and c.index in self.reason:
                rejected[self.reason[c.index]] += 1
        return rejected

    def fail(self, pool: list[Candidate]) -> NoFeasiblePlan:
        """Một lần check_reachable cho tối đa 32 pre-grasp (bản không lật, d = 0,10) để điền details.

        Gồm ứng viên đã vào goalset và ứng viên bị kiểm tĩnh loại (chưa tới daemon): grasp ngoài tầm thì
        daemon nói UNREACHABLE, rõ hơn "workspace" (suite motion: mọi đích ngoài tầm → rejected.unreachable).
        """
        kinds: dict[str, int] = {}
        diagnosable = (None, *_REASON_KEY.values())
        pending = [
            c
            for c in pool
            if (c.index in self.tried and self.reason.get(c.index) in diagnosable)
            or (c.index not in self.tried and self.reason.get(c.index) == "workspace")
        ][:MAX_DIAGNOSED]
        if pending:
            poses = np.stack([pregrasp(c.T_hand, PREGRASP_DISTANCES[0]) for c in pending])
            r = self.planner.check_reachable({"poses": poses, "ignore_aabb": None, "fingers": "open"})
            whys = one_per_pose("check_reachable", r["reasons"], len(pending))
            for c, why, ks in zip(pending, whys, r["blocking_kinds"], strict=True):
                if why in _REASON_KEY:
                    self.reason[c.index] = _REASON_KEY[why]
                for k in ks:
                    kinds[k] = kinds.get(k, 0) + 1
        return NoFeasiblePlan(len(self.tried), self.counts(pool), kinds)
