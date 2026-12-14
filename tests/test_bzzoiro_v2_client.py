from __future__ import annotations

import bzzoiro_football_api as bzzoiro


def test_get_uses_current_bzzoiro_api(monkeypatch):
    seen = {}

    class Response:
        status_code = 200

        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"ok": True}

    monkeypatch.setattr(bzzoiro, "_load_key", lambda: "test-key")
    monkeypatch.setattr(
        bzzoiro.requests,
        "get",
        lambda url, **kwargs: (seen.update(url=url, **kwargs) or Response()),
    )

    assert bzzoiro._get("events") == {"ok": True}
    assert seen["url"] == "https://sports.bzzoiro.com/api/v2/events/"


def test_get_events_translates_retired_status_values(monkeypatch):
    seen = {}
    monkeypatch.setattr(bzzoiro, "get_league_id", lambda league: 2)
    monkeypatch.setattr(bzzoiro, "_load_cached", lambda *args: None)
    monkeypatch.setattr(bzzoiro, "_save_cache", lambda *args: None)

    def fake_get_all_pages(endpoint, params):
        seen.update(endpoint=endpoint, params=params)
        return []

    monkeypatch.setattr(bzzoiro, "_get_all_pages", fake_get_all_pages)
    bzzoiro.get_events("portugal", date_from="2026-12-05", status="notstarted")

    assert seen["endpoint"] == "events"
    assert seen["params"] == {
        "league_id": 2,
        "date_from": "2026-12-05",
        "date_to": (bzzoiro.date.today() + bzzoiro.timedelta(days=7)).isoformat(),
        "status": "upcoming",
    }


def test_get_event_detail_maps_v2_odds_to_legacy_fields(monkeypatch):
    monkeypatch.setattr(bzzoiro, "_load_cached", lambda *args: None)
    monkeypatch.setattr(bzzoiro, "_save_cache", lambda *args: None)

    def fake_get(endpoint):
        if endpoint == "events/123":
            return {"id": 123, "referee": {"name": "Ref"}}
        assert endpoint == "events/123/odds"
        return {"odds": {"home_win": 2.1, "draw": 3.2, "away_win": 3.4}}

    monkeypatch.setattr(bzzoiro, "_get", fake_get)
    detail = bzzoiro.get_event_detail(123)

    assert detail["referee"] == {"name": "Ref"}
    assert (detail["odds_home"], detail["odds_draw"], detail["odds_away"]) == (2.1, 3.2, 3.4)


def test_get_all_pages_uses_v2_offset_pagination(monkeypatch):
    offsets = []

    def fake_get(endpoint, params):
        offsets.append(params["offset"])
        if params["offset"] == 0:
            return {"results": [1, 2], "next": "next"}
        return {"results": [3], "next": None}

    monkeypatch.setattr(bzzoiro, "_get", fake_get)

    assert bzzoiro._get_all_pages("events", {"limit": 2}) == [1, 2, 3]
    assert offsets == [0, 2]
