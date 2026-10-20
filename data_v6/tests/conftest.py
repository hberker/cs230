import pytest

from data_v6.distributions import werewolf
from data_v6.lib.situational import load_source


@pytest.fixture(autouse=True)
def offline_werewolf_rules(monkeypatch):
    """The werewolf generator downloads Apollo's rules text; tests use a stand-in so they never touch the network."""
    monkeypatch.setattr(load_source(werewolf.SOURCE), '_rules_cache', 'RULES (test stand-in)')
