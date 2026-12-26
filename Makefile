# Lệnh làm việc của dự án motion/ (stream D). Chạy trong thư mục motion/; `make` liệt kê các lệnh.
# Môi trường Python do uv quản lý (.venv, uv.lock). Không cần GPU, không có torch.

UV ?= uv
CODE := src tests recording
CONTRACT_V ?= 0.2.5
RELEASE := ../supervisor/dist/contract-v$(CONTRACT_V)

.DEFAULT_GOAL := help
.PHONY: help setup test lint format check lab contract-rt tuan-thu record record-all clean

help: ## Liệt kê các lệnh
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

setup: ## Cài môi trường theo uv.lock (Python 3.12, mcp 2.3.0, numpy, pyzmq; không torch)
	$(UV) sync --locked

test: ## Toàn bộ test (không cần GPU, không cần sim daemon)
	$(UV) run pytest -q

lint: ## Kiểm tra lint và định dạng code (ruff)
	$(UV) run ruff check $(CODE)
	$(UV) run ruff format --check $(CODE)

format: ## Tự sửa định dạng và lỗi lint sửa được
	$(UV) run ruff format $(CODE)
	$(UV) run ruff check --fix $(CODE)

check: lint test ## Chạy trước khi giao việc: lint rồi toàn bộ test

lab: ## Mở JupyterLab để xem các notebook
	$(UV) run jupyter lab

contract-rt: ## Chép contract_rt.py từ bản phát hành (mặc định 0.2.5), vd. make contract-rt CONTRACT_V=0.2.4; kiểm SHA-256
	cd $(RELEASE) && sha256sum --quiet -c SHA256SUMS
	cp $(RELEASE)/contract_rt.py src/franka_motion/contract_rt.py
	@want=$$(grep '  contract_rt.py$$' $(RELEASE)/SHA256SUMS | cut -d' ' -f1); \
	got=$$(sha256sum src/franka_motion/contract_rt.py | cut -d' ' -f1); \
	test "$$want" = "$$got" && echo "contract_rt $(CONTRACT_V): SHA-256 khớp bản phát hành ($$got)"

SUITE ?= motion
SERVER_motion := $(UV) run --project $(CURDIR) python -m franka_motion.motion_server
SERVER_execution := $(UV) run --project $(CURDIR) python -m franka_motion.execution_server
tuan-thu: ## Chạy MỘT suite tuân thủ của bản phát hành trên mock daemon: make tuan-thu SUITE=motion|execution
	@test "$(SUITE)" = motion -o "$(SUITE)" = execution || { echo "SUITE phải là motion hoặc execution"; exit 2; }
	$(UV) run python -I -B $(RELEASE)/kiem_tra.py --suite $(SUITE) --server "$(SERVER_$(SUITE))"

clean: ## Xóa cache của pytest, ruff, Python (giữ .venv)
	rm -rf .pytest_cache .ruff_cache
	find $(CODE) -name __pycache__ -type d -prune -exec rm -rf {} +
