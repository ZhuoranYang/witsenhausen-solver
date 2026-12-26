"""Output must describe the computation without changing the numerical path."""

from io import StringIO
from pathlib import Path
import json

import numpy as np
import pytest

from particles.scalar.adapt import solve
from particles.vector.benchmark import evaluate, fit_vector, make_policy
from particles.scalar.model import Model
from particles.records.progress import Progress
from scripts.mesh import patches


def test_reporter_keeps_search_identical():
    stream = StringIO()
    args = (Model(), 48, True)
    original = solve(*args)
    logged = solve(*args, progress=Progress(1, stream))
    assert original[2] == logged[2]
    lines = stream.getvalue()
    assert lines.count("Step ") == len(original[2])
    for word in (
        "MERGE",
        "SPLIT",
        "MOVE",
        "TAIL",
        "Phase gain",
        "J=",
        "step halvings",
        "END SEARCH",
    ):
        assert word in lines
    sparse = StringIO()
    _, e, history = solve(*args, trace=False, progress=Progress(1000, sparse))
    assert e.cost == original[1].cost and history == []
    assert "SPLIT" in sparse.getvalue()
    assert "joint site and cut" not in sparse.getvalue()
    with pytest.raises(ValueError):
        Progress(0)


def test_vector_trial_and_heldout_logs():
    stream = StringIO()
    progress = Progress(stream=stream)
    fit = fit_vector(2, 0.2, 5.0, 1010200, progress=progress)
    test = evaluate(fit, 2, progress=progress)
    raw = stream.getvalue()
    assert raw.count("Trial ") == len(fit["search"]) == 15
    assert raw.count("Scramble ") == 8
    assert "REFIT Bob" in raw and "VALIDATE" in raw and "SELECT raw" in raw
    assert test["cost"] == pytest.approx(0.15191180159073, abs=1e-10)


def test_hexagon_mesh_matches_sender_and_covers_window():
    fit = json.loads(Path("runs/regimes/d2/01/result.json").read_text())
    policy = make_policy(fit["policy"])
    area = 0.0
    for patch in patches(policy):
        # Test strictly interior points. Boundary values use one-sided limits.
        inside = 0.8 * patch + 0.2 * patch.mean(0)
        np.testing.assert_allclose(
            inside[:, 2:], policy.send(inside[:, :2]), atol=1e-12
        )
        x, y = patch[:, :2].T
        area += 0.5 * abs(x @ np.roll(y, 1) - y @ np.roll(x, 1))
    assert area == pytest.approx(400.0)
    data = json.loads(
        Path("docs/mesh.html").read_text().split("const data=")[1].split(";")[0]
    )
    t = np.linspace(-10, 10, 81)
    y = np.stack(np.meshgrid(t, t), axis=-1)
    np.testing.assert_allclose(
        data["bob"], policy.decode(y.reshape(-1, 2)).reshape(y.shape), atol=5.1e-7
    )


def test_checked_in_logs_are_complete():
    for name in ("demo", "paths", "controllers"):
        text = Path(f"runs/logs/{name}.log").read_text()
        assert f"COMPLETE   {name}" in text
        assert "Traceback" not in text
    assert text.count("MATCH   all breakpoints") == 5
    assert text.count("END SEARCH") == 10
    rows = json.loads(Path("runs/precision/reproduction.json").read_text())["scores"][:5]
    for row in rows:
        assert row["file"] in text
        assert f"J={row['cost']:.15f}" in text
