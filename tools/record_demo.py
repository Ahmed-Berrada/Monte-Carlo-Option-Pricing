"""Records the runs the web interface replays when it is hosted without a pricing service.

    python tools/record_demo.py          # writes mcpricer/webui/demo/*.json

For every example in mcpricer/webui/presets.json it stores the answers of /api/price, /api/paths and
/api/risk-grid, and it copies the calibration, validation and benchmark reports next to them.
"""

import copy
import json
from pathlib import Path

from fastapi.testclient import TestClient

from mcpricer.service.app import create_app

WEB = Path(__file__).resolve().parent.parent / "mcpricer" / "webui"
SPOT_MOVES = [-0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
VOL_MOVES = [0.1, 0.075, 0.05, 0.025, 0, -0.025, -0.05, -0.075, -0.1]


def numbers(text: str) -> list[float]:
    return [float(part) for part in str(text).split(",")]


def request_of(default: dict, overrides: dict) -> dict:
    """The request the interface sends for an example: the same merge as app.js."""
    ticket = copy.deepcopy(default)
    for group, values in overrides.items():
        ticket[group].update(values)
    model = {**ticket["model"], "spot": numbers(ticket["model"]["spot"]), "vol": numbers(ticket["model"]["vol"])}
    if ticket["product"]["underlying"] == "single":
        model["spot"], model["vol"] = model["spot"][:1], model["vol"][:1]
    return {"product": ticket["product"], "model": model, "settings": ticket["settings"]}


def compact(value):
    """Six significant digits are plenty for a chart, and keep the files small."""
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


if __name__ == "__main__":
    client = TestClient(create_app())
    config = json.loads((WEB / "presets.json").read_text(encoding="utf-8"))
    demo = WEB / "demo"
    demo.mkdir(exist_ok=True)

    def call(path: str, body: dict) -> dict:
        response = client.post(f"/api/{path}", json=body)
        assert response.status_code == 200, (path, response.text)
        return response.json()

    for preset in config["presets"]:
        body = request_of(config["default"], preset["ticket"])
        record = {"request": body, "price": call("price", body)}
        record["paths"] = call("paths", {"product": body["product"], "model": body["model"], "count": 140,
                                         "seed": body["settings"]["seed"]})  # fmt: skip
        record["grid"] = None
        if body["product"]["type"] != "american":
            settings = {**body["settings"], "greeks": False, "paths": min(body["settings"]["paths"], 1 << 18)}
            floor = min(body["model"]["vol"]) if body["model"]["type"] == "black_scholes" else 0.2
            vols = [v for v in VOL_MOVES if floor + v > 0.02 and v > -0.1 or body["model"]["type"] == "black_scholes"
                    and floor + v > 0.02]  # fmt: skip
            record["grid"] = call("risk-grid", {**body, "settings": settings, "spot_moves": SPOT_MOVES,
                                                "vol_moves": vols})  # fmt: skip
        (demo / f"preset-{preset['id']}.json").write_text(json.dumps(compact(record)), encoding="utf-8")
        print(f"{preset['id']}: {record['price']['price']:.5f} on the {record['price']['device']}")

    (demo / "calibration.json").write_text(json.dumps(compact(client.get("/api/calibration").json())), encoding="utf-8")
    for name in ("validation", "benchmarks"):
        response = client.get(f"/api/{name}")
        if response.status_code == 200:
            (demo / f"{name}.json").write_text(json.dumps(compact(response.json())), encoding="utf-8")
