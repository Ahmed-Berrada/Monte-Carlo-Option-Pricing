import json

from mcpricer.bench import main


def test_bench_writes_a_complete_report(tmp_path, capsys):
    out = tmp_path / "result.json"
    assert main(["--paths", "20000", "--loop-paths", "2000", "--repeats", "2", "--out", str(out)]) == 0

    report = json.loads(out.read_text())
    assert report["machine"]["cpu"]
    assert report["contract"]["strike"] == 105.0
    assert abs(report["black_scholes"] - 8.0214) < 5e-5
    for name in ("python_loop", "numpy"):
        result = report["results"][name]
        assert len(result["seconds"]) == 2
        assert result["ns_per_path"] > 0
    assert report["results"]["python_loop"]["paths"] == 2000
    assert report["results"]["numpy"]["paths"] == 20000
    assert "| numpy |" in capsys.readouterr().out
