"""Host port publishing in the documented Docker Compose stack."""

from pathlib import Path

import yaml


def test_api_port_is_published_only_on_loopback() -> None:
    compose = Path(__file__).resolve().parents[1] / "examples/docker/docker-compose.yml"
    services = yaml.safe_load(compose.read_text(encoding="utf-8"))["services"]
    assert services["dikw-core"]["ports"] == ["127.0.0.1:8765:8765"]
