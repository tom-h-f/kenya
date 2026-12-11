import asyncio
import time

import pytest

from kenya_monitor.accounts import metrics_cap
from kenya_monitor.pacing import AccountPacer


def test_metrics_cap_scales_with_pool():
    assert metrics_cap(0, 8, 200) == 200
    assert metrics_cap(10, 8, 200) == 200
    assert metrics_cap(54, 8, 200) == 432


def test_the_wall_clock_pacing_model_is_gone():
    """`posts_gap_hours` and its two env knobs described an inter-pass gap that
    nothing called - cycles run back to back, throttled by per-account pacing.
    They were documented as live, so tuning them changed nothing."""
    import kenya_monitor.accounts as accounts
    import kenya_monitor.config as config

    assert not hasattr(accounts, "posts_gap_hours")
    assert not hasattr(config, "POSTS_MIN_GAP_HOURS")
    assert not hasattr(config, "POSTS_MAX_GAP_HOURS")


@pytest.mark.asyncio
async def test_per_account_pacer_allows_parallel_accounts():
    pacer = AccountPacer(lo=0.2, hi=0.2)
    started = time.monotonic()
    await asyncio.gather(pacer.acquire("a"), pacer.acquire("b"))
    assert time.monotonic() - started < 0.1


@pytest.mark.asyncio
async def test_per_account_pacer_blocks_same_account():
    pacer = AccountPacer(lo=0.15, hi=0.15)
    await pacer.acquire("a")
    pacer.release("a")
    started = time.monotonic()
    await pacer.acquire("a")
    assert time.monotonic() - started >= 0.14


class _FakePool:
    _order_by = ""

    def __init__(self, accounts):
        self.accounts = accounts
        self.login_all_calls = []
        self.relogin_calls = []

    async def accounts_info(self):
        return self.accounts

    async def add_account(self, **kw):
        self.accounts.append({"username": kw["username"], "active": False, "error_msg": None})

    async def get_account(self, username):
        return None

    async def login_all(self, usernames=None):
        self.login_all_calls.append(usernames)

    async def relogin(self, usernames):
        self.relogin_calls.append(usernames)

    async def stats(self):
        return {"total": len(self.accounts), "active": 0, "inactive": len(self.accounts)}

    get_for_queue_or_wait = unlock = None


class _FakeApi:
    def __init__(self, pool):
        self.pool = pool


def _acc(username):
    from kenya_monitor.config import XAccount

    return XAccount(username=username, password="p", email="e", email_password="ep")


@pytest.mark.asyncio
async def test_a_pass_logs_in_only_accounts_it_added():
    from kenya_monitor.accounts import sync_accounts

    pool = _FakePool([{"username": "dead", "active": False, "error_msg": None}])
    await sync_accounts(_FakeApi(pool), [_acc("dead"), _acc("fresh")])
    assert pool.login_all_calls == [["fresh"]]
    assert pool.relogin_calls == []


@pytest.mark.asyncio
async def test_maintenance_never_relogs_a_suspended_account():
    from kenya_monitor.accounts import sync_accounts

    pool = _FakePool([
        {"username": "banned", "active": False, "error_msg": "(64) Your account is suspended and is not permitted to access this feature."},
        {"username": "expired", "active": False, "error_msg": "(32) Could not authenticate you"},
    ])
    await sync_accounts(_FakeApi(pool), [], relogin_failed=True)
    assert pool.login_all_calls == [None]
    assert pool.relogin_calls == [["expired"]]


@pytest.mark.asyncio
async def test_drain_keeps_partial_rows_and_reports_the_failure():
    from kenya_monitor.fetch import drain

    async def stream():
        yield 1
        yield 2
        raise RuntimeError("ApiError")

    async def clean():
        yield 1

    assert await drain(stream(), "t") == ([1, 2], False)
    assert await drain(clean(), "t") == ([1], True)
