"""Server MCP `execution` (stdio): `uv run --project /…/motion python -m franka_motion.execution_server`."""

from franka_motion.servers import build_server


def main() -> None:
    build_server("execution").run()


if __name__ == "__main__":
    main()
