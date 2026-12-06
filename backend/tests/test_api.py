from fastapi.testclient import TestClient

from backend.api import main


client = TestClient(main.app)


def test_health_describes_demo_components() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "demo behavior" in body["message"]
    assert body["components"]["explanation_service"] in {
        "groq_configured",
        "rule_based_fallback",
    }


def test_analyze_rejects_out_of_range_query_values() -> None:
    response = client.post("/analyze?v1=101&v2=5&v3=24")
    assert response.status_code == 422


def test_simulation_reports_signed_score_change(monkeypatch) -> None:
    from backend.services import ds_service

    scores = iter([{"churn_probability": 0.4}, {"churn_probability": 0.5}])
    monkeypatch.setattr(ds_service, "predict", lambda values: next(scores))
    response = client.post("/simulate?v1=50&v2=5&v3=24&change=0.3")
    assert response.status_code == 200
    assert response.json()["impact"] == 0.1
    assert response.json()["metadata"]["relative_score_reduction_percent"] == -25.0
    assert response.json()["metadata"]["direction"] == "score increased"


def test_analysis_errors_do_not_leak_exception_text(monkeypatch) -> None:
    from backend.services import orchestrator

    def fail(_values):
        raise RuntimeError("private provider token detail")

    monkeypatch.setattr(orchestrator, "run_analysis", fail)
    response = client.post("/analyze?v1=50&v2=5&v3=24")
    assert response.status_code == 500
    assert "private provider" not in response.text


def test_analyze_limits_requests_per_client_ip(monkeypatch) -> None:
    from backend.services import orchestrator

    monkeypatch.setattr(main, "_ANALYSIS_RATE_LIMIT", 2)
    main._analysis_windows.clear()
    monkeypatch.setattr(
        orchestrator,
        "run_analysis",
        lambda _values: {
            "ds_output": {
                "churn_probability": 0.2,
                "risk_level": "Medium",
                "drivers": [],
                "interpretation": "Illustrative demo band",
                "score_notice": "Toy model score",
            },
            "explanation": "Rule based demo commentary",
        },
    )

    assert client.post("/analyze?v1=50&v2=5&v3=24").status_code == 200
    assert client.post("/analyze?v1=50&v2=5&v3=24").status_code == 200
    limited = client.post("/analyze?v1=50&v2=5&v3=24")
    assert limited.status_code == 429
    assert limited.json()["error"] == "Analysis rate limit exceeded. Try again shortly."


def test_analysis_does_not_persist_profile_inputs(monkeypatch, tmp_path) -> None:
    from backend.services import ds_service, genai_service, orchestrator

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ds_service, "predict", lambda _values: {
        "churn_probability": 0.2,
        "risk_level": "Medium",
        "drivers": [],
    })
    monkeypatch.setattr(genai_service, "generate_explanation", lambda _result: "Demo explanation")

    result = orchestrator.run_analysis([50, 5, 24])

    assert result["explanation"] == "Demo explanation"
    assert not (tmp_path / "data").exists()
