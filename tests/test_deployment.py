from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_compose_separates_and_hardens_services() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "risk-api:" in compose and "food-api:" in compose
    assert "Dockerfile.risk" in compose and "Dockerfile.food" in compose
    assert compose.count("read_only: true") == 2
    assert compose.count("no-new-privileges:true") == 2
    assert compose.count("cap_drop:") == 2
    assert "RITMAGULA_RISK_PORT:-8000" in compose
    assert "RITMAGULA_FOOD_PORT:-8001" in compose
    assert compose.count("RITMAGULA_ENV: production") == 2
    assert compose.count("RITMAGULA_AUTH_MODE: api_key") == 2
    assert compose.count("RITMAGULA_API_KEY_FILE: /run/secrets/api_key") == 2
    assert compose.count("pids_limit: 128") == 2
    assert "secrets:" in compose and "file: ${RITMAGULA_API_KEY_FILE" in compose
    assert compose.count('RITMAGULA_USE_RELEASE_REGISTRY: "true"') == 2
    assert compose.count("RITMAGULA_RELEASE_REGISTRY: /app/artifacts/release_registry.json") == 2
    assert compose.count("./artifacts:/app/artifacts:ro") == 2
    assert "RITMAGULA_FOOD_MODE: mvp_assist" in compose
    assert 'RITMAGULA_MVP_USE_SEGMENTER: "true"' in compose


def test_container_entrypoints_disable_access_logs_and_run_non_root() -> None:
    for name in ["Dockerfile.risk", "Dockerfile.food"]:
        dockerfile = (ROOT / name).read_text(encoding="utf-8")
        assert "USER ritmagula" in dockerfile
        assert "HEALTHCHECK" in dockerfile
        assert '"--no-access-log"' in dockerfile
        assert '"--limit-concurrency"' in dockerfile
        assert '"--timeout-keep-alive"' in dockerfile
        assert "adduser --system" in dockerfile


def test_training_checkpoints_are_excluded_from_container_context() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "artifacts/food/experiments" in ignored
    assert "!artifacts/food/experiments/segformer_b0.onnx" in ignored
    assert "artifacts/food/nutrition_seed_*.onnx" in ignored
    assert "artifacts/experiments" in ignored
    assert "artifacts/risk_deep" in ignored
