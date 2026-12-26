"""Server MCP `motion` (stdio): `uv run --project /…/motion python -m franka_motion.motion_server`."""

from franka_motion.servers import build_server


def main() -> None:
    build_server("motion").run()


if __name__ == "__main__":
    main()
