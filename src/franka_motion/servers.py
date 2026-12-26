"""Hai server MCP (stdio) của dự án motion/ (TOOL_CONTRACT §10.1, QUYET_DINH Q22): `motion`, `execution`.

Mỗi tool là một phương thức của `MotionTools` / `ExecutionTools`, bọc bằng `contract_tool` của bản chép
`contract_rt` (khung 0.2, `isError`, ảnh theo sau). Server khởi động không cần daemon: thiếu daemon thì từng
lời gọi trả `BACKEND_UNAVAILABLE` (§10.3). Không bao giờ đọc `FRANKA_SIM_EVAL_ADDR` (Q12).
"""

import os
from collections.abc import Mapping

from mcp.server.mcpserver import MCPServer

from franka_motion import contract_rt as rt
from franka_motion.execution_tools import ExecutionTools
from franka_motion.motion_tools import MotionTools

DESCRIPTIONS = {
    "plan_grasp": (
        "Lập quỹ đạo gắp từ handle grasps_id (của generate_grasps). prefer: index trong ảnh của "
        "generate_grasps, thử TỪNG CÁI đúng thứ tự; only=true: chỉ thử prefer; exclude: bỏ index; "
        "avoid_exec: exec_id của các lần gắp đã hỏng (bỏ grasp gần chúng); lift_m ∈ [0,13; 0,25]. "
        "Không làm robot động. Trả plan_id (dùng MỘT lần với execute_plan) và một ảnh: tay ở pre-grasp "
        "(vàng), ở grasp (xanh lá), đường TCP (xanh lơ)."
    ),
    "plan_motion": (
        "Lập quỹ đạo target='home' (về tư thế nhà; tự chèn retreat nếu tay đang kẹt) hoặc 'retreat' (lùi "
        "back_m ∈ [0,03; 0,20] ngược hướng tiến của tay rồi lên cao, thoát được khi tay đang chạm vật). "
        "Không làm robot động, không ảnh. Trả plan_id cho execute_plan."
    ),
    "execute_plan": (
        "Chạy một plan_id (của plan_grasp hoặc plan_motion), speed ∈ (0; 1]. Plan dùng MỘT lần. Robot đã "
        "động thì luôn ok: true: kết cục ở completed, stop_reason, gripper, grasp_check. Ảnh table_cam chụp "
        "sau khi robot dừng, vòng tròn xanh lơ đánh dấu TCP. Tối đa 3 lần thử gắp mỗi lần chạy."
    ),
    "check_grasp": (
        "Kiểm còn giữ vật không, robot KHÔNG động: đọc khe ngón, chờ hold_s ∈ (0; 5] giây, đọc lại, chụp "
        "camera (table_cam | wrist_cam). Trả holding, gap_m, gap_change_m và ảnh."
    ),
    "set_gripper": "Mở hoặc đóng kẹp (action: open | close). Thả vật = set_gripper('open'). Không ảnh.",
    "robot_state": (
        "Trạng thái robot, không làm robot động: tcp_xyz, tcp_height_m, gripper {gap_m, holding}, at_home, "
        "world_id, seq. Không trả giá trị khớp."
    ),
}
INSTRUCTIONS = {
    "motion": "Lập quỹ đạo, không làm robot động: plan_grasp từ grasps_id; plan_motion về home hoặc lùi ra.",
    "execution": "Nơi duy nhất làm robot động: execute_plan; thêm check_grasp, set_gripper, robot_state.",
}


def build_server(name: str, env: Mapping[str, str] = os.environ) -> MCPServer:
    """`motion` hoặc `execution`: tool đúng SERVER_TOOLS, tham số đúng TOOL_PARAMS của contract_rt."""
    impl = MotionTools(env) if name == "motion" else ExecutionTools(env)
    server = MCPServer(name, instructions=INSTRUCTIONS[name])
    for tool in rt.SERVER_TOOLS[name]:
        server.add_tool(rt.contract_tool(getattr(impl, tool)), name=tool, description=DESCRIPTIONS[tool])
    return server
