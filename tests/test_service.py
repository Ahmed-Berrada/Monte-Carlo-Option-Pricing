"""The HTTP service: valid requests are priced, invalid or oversized ones are refused with a reason."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("scipy")

from fastapi.testclient import TestClient  # noqa: E402

from mcpricer.service.app import create_app  # noqa: E402

CPU = {"device": "cpu", "paths": 50_000}


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["default_device"] in ("gpu", "cpu")


def test_the_page_it_serves_uses_the_service(client):
    page = client.get("/").text
    assert 'name="mcpricer-engine" content="service"' in page


def test_price_with_reference_greeks_and_convergence(client):
    body = client.post("/api/price", json={"settings": {**CPU, "greeks": True}}).json()
    assert body["reference"]["method"] == "Black-Scholes"
    assert abs(body["reference"]["z"]) < 4
    assert len(body["convergence"]) == 40 and body["convergence"][-1]["price"] == body["price"]
    assert 0.4 < body["greeks"]["delta"][0]["value"] < 0.8
    assert body["device"] == "cpu"


@pytest.mark.parametrize(
    "request_body",
    [
        {"product": {"type": "barrier"}},
        {"product": {"type": "asian"}},
        {"product": {"type": "lookback"}, "model": {"dividend": 0.01}},
        {"product": {"type": "digital"}},
        {"product": {"type": "american", "kind": "put"}},
        {"product": {"type": "european"}, "model": {"type": "heston"}},
        {"product": {"type": "european"}, "model": {"type": "local_vol"}},
        {"product": {"type": "autocall", "underlying": "worst", "maturity": 2, "observations": 8},
         "model": {"spot": [100, 80, 120], "vol": [0.25, 0.3, 0.2]}},
        {"product": {"type": "european", "underlying": "basket", "strike": 1.0}, "model": {"spot": [100, 50]}},
    ],
)  # fmt: skip
def test_every_product_family_prices(client, request_body):
    response = client.post("/api/price", json={**request_body, "settings": CPU})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["price"] > 0 and body["std_error"] > 0
    if body["reference"] and body["reference"]["bound"] is None:
        assert abs(body["reference"]["z"]) < 4


@pytest.mark.parametrize(
    ("request_body", "fragment"),
    [
        ({"product": {"strike": -1}}, "greater than 0"),
        ({"product": {"type": "swaption"}}, "Input should be"),
        ({"settings": {"paths": 10}}, "greater than or equal to 1000"),
        ({"product": {"surprise": 1}}, "Extra inputs"),
        ({"model": {"spot": [100] * 9}}, "at most 8"),
        ({"model": {"spot": [100, 100, 100], "correlation": -0.6}}, "not possible"),
        ({"product": {"underlying": "worst", "strike": 100}, "model": {"spot": [100, 100]}}, "performances"),
        ({"product": {"type": "autocall", "observations": 4, "first_call": 9}}, "first_call"),
        ({"settings": {"paths": 1 << 28}, "product": {"maturity": 30}, "model": {"type": "heston"}}, "the limit"),
    ],
)
def test_bad_requests_are_refused_with_a_reason(client, request_body, fragment):
    response = client.post("/api/price", json=request_body)
    assert response.status_code == 422
    assert fragment in response.text


def test_risk_grid(client):
    body = client.post("/api/risk-grid", json={"spot_moves": [-0.1, 0, 0.1], "vol_moves": [0], "settings": CPU}).json()
    assert body["scenarios"] == 4
    assert body["pnl"][0][0] < 0 < body["pnl"][2][0] and abs(body["pnl"][1][0]) < 1e-12


def test_sample_paths(client):
    request = {"product": {"type": "autocall", "underlying": "worst", "observations": 4}, "model": {"spot": [100, 80]}}
    body = client.post("/api/paths", json={**request, "count": 7}).json()
    assert len(body["levels"]) == 7 and len(body["levels"][0]) == len(body["times"])
    assert body["times"][0] == 0 and all(path[0] == 1.0 for path in body["levels"])
    assert body["marks"]["ki_barrier"] == 0.6 and body["marks"]["autocall_barrier"][-1] is None


def test_sample_calibration(client):
    body = client.get("/api/calibration").json()
    assert body["synthetic"] is True and body["inside_spread"] == 1.0
    assert abs(body["fitted"]["rho"] - body["truth"]["rho"]) < 0.03
    assert len(body["slices"]) == 5
