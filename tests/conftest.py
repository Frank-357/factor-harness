import pytest

from factor_harness.data import make_panel


@pytest.fixture(scope="session")
def panel():
    return make_panel()


class Fixed:
    """Proposer that offers a fixed list once, then nothing."""

    def __init__(self, *texts):
        from factor_harness.expr import parse

        self.exprs = [parse(t) for t in texts]
        self.calls = 0

    def propose(self, ctx, k):
        self.calls += 1
        return self.exprs if ctx.round == 0 else []


@pytest.fixture
def fixed():
    return Fixed
