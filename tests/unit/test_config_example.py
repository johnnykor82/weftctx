"""config.yaml.example is generated from config.py + config_docs.py and must not go stale."""
import importlib.util
import os

import pytest
import yaml

from weftctx_plugin import config as C
from weftctx_plugin import config_docs as D

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE = os.path.join(ROOT, "config.yaml.example")
SECRETS = {"embedding_api_key", "reranker_api_key", "enricher_api_key",
           "enricher_fallback_api_key"}


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location(
        "gen_config_example", os.path.join(ROOT, "scripts", "gen_config_example.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _group_prefixes():
    prefixes = set()
    for path in C.KEY_PATHS.values():
        parts = path.split(".")[:-1]
        for i in range(1, len(parts) + 1):
            prefixes.add(".".join(parts[:i]))
    return prefixes


def test_every_path_has_a_description():
    for path in C.KEY_PATHS.values():
        assert D.DESCRIPTIONS.get(path, "").strip(), path


def test_every_path_has_an_english_description():
    assert set(D.DESCRIPTIONS_EN) == set(D.DESCRIPTIONS)
    for path in C.KEY_PATHS.values():
        assert D.DESCRIPTIONS_EN.get(path, "").strip(), path


def test_every_group_has_title_and_intro():
    for prefix in _group_prefixes():
        title, intro = D.GROUP_TITLES[prefix]
        assert title.strip() and intro.strip(), prefix


def test_every_group_has_an_english_title_and_intro():
    assert set(D.GROUP_TITLES_EN) == set(D.GROUP_TITLES)
    for prefix in _group_prefixes():
        title, intro = D.GROUP_TITLES_EN[prefix]
        assert title.strip() and intro.strip(), prefix


def test_no_documentation_for_unknown_paths():
    assert set(D.DESCRIPTIONS) <= set(C.KEY_PATHS.values())
    assert set(D.GROUP_TITLES) <= _group_prefixes()


def test_secret_keys_are_marked():
    for key in SECRETS:
        assert "секрет" in D.DESCRIPTIONS[C.KEY_PATHS[key]].lower()


def test_example_on_disk_is_up_to_date(gen):
    with open(EXAMPLE, encoding="utf-8") as f:
        assert f.read() == gen.render(), "run: python scripts/gen_config_example.py"


def test_generation_is_deterministic(gen):
    assert gen.render() == gen.render()


def test_example_round_trips_to_defaults():
    with open(EXAMPLE, encoding="utf-8") as f:
        flat = C.flatten_yaml(yaml.safe_load(f))
    # internal keys are real registry keys but deliberately not documented
    assert set(flat) == set(C.DEFAULT_CONFIG) - set(C.INTERNAL_KEYS)
    for key in C.INTERNAL_KEYS:
        assert key not in flat, key
    for key, value in C.DEFAULT_CONFIG.items():
        if key in C.INTERNAL_KEYS:
            continue
        if key in SECRETS:
            assert flat[key] == "", key
        else:
            assert flat[key] == value and type(flat[key]) is type(value), key


def test_check_flag_detects_stale_file(gen, tmp_path, monkeypatch):
    stale = tmp_path / "config.yaml.example"
    stale.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(gen, "OUTPUT", str(stale))
    assert gen.main(["--check"]) == 1
    stale.write_text(gen.render(), encoding="utf-8")
    assert gen.main(["--check"]) == 0
