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


def test_container_entrypoints_disable_access_logs_and_run_non_root() -> None:
    for name in ["Dockerfile.risk", "Dockerfile.food"]:
        dockerfile = (ROOT / name).read_text(encoding="utf-8")
        assert "USER ritmagula" in dockerfile
        assert "HEALTHCHECK" in dockerfile
        assert '"--no-access-log"' in dockerfile
        assert "adduser --system" in dockerfile
