import pytest

import lumen
from lumen.config import _C


def test_unknown_settings_are_rejected():
    with pytest.raises(AttributeError):
        lumen.config.memory_caching = False


def test_config_is_a_single_shared_instance():
    assert lumen.config is _C.config
    assert isinstance(lumen.config, _C.Config)
