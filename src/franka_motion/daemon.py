"""Client sim daemon của motion/execution (sim/notes/daemon_rpc.md §1).

Một socket REQ mỗi lời gọi, req_id, deadline = đồng hồ + thời gian chờ của verb, và ba kết cục lỗi khác nhau
về việc thế giới có thể đã đổi hay chưa.
"""

import os
import time
from collections.abc import Callable, Mapping
from typing import Any

import zmq

from franka_motion import contract_rt as rt

SIM_ADDR_ENV = "FRANKA_SIM_ADDR"
MOTION_VERBS = ("run_plan", "gripper", "execute")  # verb làm robot/kẹp động: chỉ gửi qua send_motion


def resolve_addr(addr: str | None = None) -> str:
    return addr or os.environ.get(SIM_ADDR_ENV) or rt.DEFAULT_SIM_ADDR


def build_request(
    verb: str,
    args: Mapping[str, Any] | None,
    *,
    clock: Callable[[], float] = time.time,
    new_id: Callable[[], str] = rt.new_req_id,
    timeouts: Mapping[str, float] | None = None,
) -> tuple[str, float, list[bytes]]:
    """(req_id, thời gian chờ, frame). Chỉ verb kênh tool: motion/execution không bao giờ chạm kênh chấm."""
    if rt.channel_of(verb) != "tool":
        raise ValueError(f"{verb!r} không phải verb kênh tool {rt.TOOL_VERBS}")
    args = dict(args or {})
    timeout = (timeouts or {}).get(verb) or rt.timeout_for(verb, args)
    req_id = new_id()
    return req_id, timeout, rt.encode_request(verb, args, req_id=req_id, deadline=clock() + timeout)


class Silent(TimeoutError):
    """Không có trả lời trong thời gian chờ. Request ĐÃ rời client: daemon có thể vẫn chạy nó."""


class DaemonRpcError(RuntimeError):
    """Daemon trả lỗi tầng RPC (§1.5): PROTOCOL, UNKNOWN_VERB, FORBIDDEN_VERB, BAD_ARGS, EXPIRED, INTERNAL."""

    def __init__(self, verb: str, reply: rt.Reply) -> None:
        self.verb, self.reply, self.code = verb, reply, reply.error["code"]
        super().__init__(f"{verb}: {self.code}: {reply.error['message']}")


def exchange(addr: str, verb: str, req_id: str, timeout: float, frames: list[bytes]) -> rt.Reply:
    """connect → send → poll → recv → close (LINGER 0), một socket mới cho mỗi lời gọi (§1.4)."""
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(addr)
        sock.send_multipart(frames)
        if not sock.poll(int(timeout * 1000)):
            raise Silent(f"{verb}: không có trả lời sau {timeout:.1f} s (req_id {req_id})")
        reply = rt.decode_reply(sock.recv_multipart())
    finally:
        sock.close(linger=0)
    if not reply.ok and reply.req_id in (req_id, None):  # PROTOCOL có thể không đọc được req_id → null
        raise DaemonRpcError(verb, reply)
    if reply.req_id != req_id:
        raise rt.WireError(f"{verb}: reply cho req_id {reply.req_id}, đã gửi {req_id}")
    problems = rt.check_result(verb, reply.result)
    if problems:
        raise rt.WireError(f"{verb}: result sai giao thức: {problems[:3]}")
    return reply


class DaemonUnavailable(RuntimeError):
    """Thế giới KHÔNG đổi: verb chỉ đọc không trả lời, hoặc lệnh chuyển động CHƯA gửi (ping hỏng)."""

    def __init__(self, verb: str, why: str) -> None:
        self.verb = verb
        super().__init__(f"{verb}: sim daemon không sẵn sàng ({why})")


class DaemonLost(RuntimeError):
    """Lệnh chuyển động ĐÃ gửi, không có trả lời: robot có thể đã động (§9.2, `backend_lost`)."""

    def __init__(self, verb: str, req_id: str, timeout: float) -> None:
        self.verb, self.req_id, self.timeout = verb, req_id, timeout
        super().__init__(f"{verb}: đã gửi (req_id {req_id}), không có trả lời sau {timeout:.1f} s")


class DaemonClient:
    """`call`: verb không làm robot động. `send_motion`: run_plan / gripper / execute, ping trước khi gửi."""

    def __init__(
        self,
        addr: str | None = None,
        *,
        clock: Callable[[], float] = time.time,
        new_id: Callable[[], str] = rt.new_req_id,
        timeouts: Mapping[str, float] | None = None,
    ) -> None:
        self.addr, self._clock, self._new_id = resolve_addr(addr), clock, new_id
        self._timeouts = dict(timeouts or {})

    def request(self, verb: str, args: Mapping[str, Any] | None = None) -> tuple[str, float, list[bytes]]:
        return build_request(verb, args, clock=self._clock, new_id=self._new_id, timeouts=self._timeouts)

    def call(self, verb: str, args: Mapping[str, Any] | None = None) -> rt.Reply:
        if verb in MOTION_VERBS:
            raise ValueError(f"{verb} làm robot động: dùng send_motion")
        req_id, timeout, frames = self.request(verb, args)
        try:
            return exchange(self.addr, verb, req_id, timeout, frames)
        except Silent:
            raise DaemonUnavailable(verb, f"không trả lời sau {timeout:.1f} s") from None

    def ping(self) -> rt.Reply:
        return self.call("ping")

    def send_motion(self, verb: str, args: Mapping[str, Any] | None = None) -> rt.Reply:
        if verb not in MOTION_VERBS:
            raise ValueError(f"{verb} không làm robot động: dùng call")
        self.ping()  # hỏng ở đây thì lệnh chưa rời client: DaemonUnavailable
        req_id, timeout, frames = self.request(verb, args)
        try:
            return exchange(self.addr, verb, req_id, timeout, frames)
        except Silent:
            raise DaemonLost(verb, req_id, timeout) from None
