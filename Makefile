.PHONY: install lint typecheck test demo benchmark
install:
	uv sync --extra dev
lint:
	uv run ruff format --check .
	uv run ruff check .
typecheck:
	uv run mypy src
test:
	uv run pytest
demo:
	uv run buckling-ml --output artifacts/demo --epochs 20
benchmark:
	uv run buckling-ml --output artifacts --epochs 120

