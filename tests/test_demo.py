import config
from ratelimit import RateLimiter


def test_rate_limit_per_visitor_and_per_day():
    now = [1_000_000.0]
    rl = RateLimiter(per_ip_per_hour=2, per_day=3, clock=lambda: now[0])
    assert rl.allow("a")[0] and rl.allow("a")[0]
    assert rl.allow("a")[0] is False                      # 3rd in the same hour
    assert rl.allow("b")[0] is True                       # another visitor is fine
    assert rl.allow("c") == (False, "The demo's daily question limit is used up. Please try again tomorrow.")
    now[0] += 3601                                        # an hour later "a" is allowed again, but the day is full
    assert rl.allow("a")[0] is False


def test_demo_mode_blocks_indexing_and_waits_for_the_index(monkeypatch):
    import app as web
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(web.assistant, "retriever", None)
    client = web.app.test_client()
    assert client.post("/api/index", json={"repos": ["https://github.com/a/b"]}).status_code == 403
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 503
    assert b"pre-indexed" in client.get("/").data
