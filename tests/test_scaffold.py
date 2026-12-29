import importlib
import re
import tomllib
from pathlib import Path

import pytest

import portfolio_lab
from portfolio_lab import cli, config

ROOT = Path(__file__).resolve().parents[1]
SUBPACKAGES = ["data", "construct", "backtest", "risk", "stress", "report"]


def test_the_version_is_the_same_everywhere():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = declared["project"]["version"]
    assert portfolio_lab.__version__ == version == "1.0.0"
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in lock["package"] if p["name"] == "portfolio-lab"] == [version]
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.findall(r"^version: (\S+)$", citation, flags=re.MULTILINE) == [version]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name):
    assert importlib.import_module(f"portfolio_lab.{name}").__doc__


def test_research_split_is_fixed():
    # Changing these moves the holdout; it must also change research/PLAN.md.
    assert config.DEV_END == "2010-12-31"
    assert config.HOLDOUT_START == "2011-01-01"
    # Frozen in step 7a's last commit (research/PLAN.md §13); None until then.
    assert config.HOLDOUT_END is None or config.HOLDOUT_END == "2026-08-31"
    assert config.PREREG_TAG == "prereg-v1"


def test_cache_dir_default_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv(config.CACHE_ENV_VAR, raising=False)
    assert config.cache_dir() == Path.home() / ".cache" / "portfolio-lab"
    monkeypatch.setenv(config.CACHE_ENV_VAR, str(tmp_path))
    assert config.cache_dir() == tmp_path


def test_cli_help_without_command(capsys):
    assert cli.main([]) == 0
    assert "portfolio-lab" in capsys.readouterr().out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert portfolio_lab.__version__ in capsys.readouterr().out
