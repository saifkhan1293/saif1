"""SAIF1_CACHE_DIR: the cache is irreplaceable, so its location must be overridable, and a bad override must
fail loudly instead of silently creating an empty cache."""

import importlib
from pathlib import Path

import pytest

import saif1.config as config
from saif1.exceptions import SAIF1Error


def test_default_when_unset():
    assert config.resolve_cache_dir({}) == config.PROJECT_ROOT / "data" / "cache"


def test_blank_is_treated_as_unset():
    assert config.resolve_cache_dir({config.CACHE_DIR_ENV: "   "}) == config.PROJECT_ROOT / "data" / "cache"


def test_override_used(tmp_path):
    assert config.resolve_cache_dir({config.CACHE_DIR_ENV: str(tmp_path)}) == tmp_path


@pytest.fixture
def reloaded(monkeypatch):
    """Re-import config + cache under a given env, restoring the originals afterwards."""
    import saif1.data.cache as cache

    def _reload(value):
        if value is None:
            monkeypatch.delenv(config.CACHE_DIR_ENV, raising=False)
        else:
            monkeypatch.setenv(config.CACHE_DIR_ENV, value)
        importlib.reload(config)
        return importlib.reload(cache)

    yield _reload
    monkeypatch.delenv(config.CACHE_DIR_ENV, raising=False)
    importlib.reload(config)
    importlib.reload(cache)


def test_missing_override_dir_refused(reloaded, tmp_path):
    cache = reloaded(str(tmp_path / "not_mounted"))
    with pytest.raises(SAIF1Error, match="does not exist"):
        cache.enable_cache()
    assert not (tmp_path / "not_mounted").exists()   # and it did not create an empty cache


def test_existing_override_dir_accepted(reloaded, tmp_path):
    cache = reloaded(str(tmp_path))
    cache.enable_cache()   # must not raise
