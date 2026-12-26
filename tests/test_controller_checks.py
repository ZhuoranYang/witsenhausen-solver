"""Regression checks for the examples and math on the repository front page."""

import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from particles.scalar.quadrature import ScalarPair, evaluate
from particles.regimes import linear_pair


def spec(a, b):
    return dict(type="odd_piecewise_affine", intercepts=[a], slopes=[b], breakpoints=[])


@pytest.mark.parametrize("gain,sigma", [(0, 0.5), (0.05, 5.0), (0.8, 5.0), (1.0, 10.0)])
def test_linear_integral_and_posterior(gain, sigma):
    f = spec(0, gain)
    expected = linear_pair(0.2, sigma, gain)
    score, rmse = evaluate(f, 0.2, sigma, gain)
    assert rmse == 0
    assert abs(score["cost"] - expected["cost"]) < 1e-12
    y = np.linspace(-2 * sigma, 2 * sigma, 31)
    np.testing.assert_allclose(
        ScalarPair(f, sigma).decode(y), expected["bob"] * y, atol=2e-11
    )


def test_two_point_posterior():
    f = ScalarPair(spec(3.0, 0.0), 5.0)
    z = np.r_[-100.0, -3.0, 0.0, 0.01, 0.6, 2.0, 100.0]
    np.testing.assert_allclose(f.decode(z), 3 * np.tanh(3 * z), atol=1e-13)
    np.testing.assert_array_equal(f.send(z), np.where(z < 0, -3, 3))


def test_stored_scalar_precision():
    report = json.loads(Path("runs/precision/reproduction.json").read_text())
    assert len(report["scores"]) == 8
    for r in report["scores"]:
        source = json.loads(Path(r["file"]).read_text())
        setting = source["setting"]
        fresh, _ = evaluate(source["controller"], setting["k"], setting["sigma"])
        assert abs(fresh["cost"] - r["cost"]) < 2e-13
        assert abs(fresh["stage1"] + fresh["mmse"] - r["cost"]) < 2e-13


@pytest.mark.parametrize("d", [2, 3])
def test_all_accepted_states(d):
    base = Path("runs/vector")
    hist = json.loads((base / f"path{d}.json").read_text())["history"]
    old = json.loads((base / f"d{d}.json").read_text())
    assert [r["operation"] for r in hist] == [
        "seed",
        *(["move"] * len(old["moves"])),
        "split",
    ]
    assert np.all(np.diff([r["cost"] for r in hist]) < 0)
    for j, r in enumerate(hist):
        assert r["step"] == j
        assert len(r["sites"]) == len(r["priors"]) == len(r["offsets"])
        assert sum(r["priors"]) == pytest.approx(1.0)
        assert r["cost"] == pytest.approx(r["movement"] + r["estimation"])
    np.testing.assert_allclose(hist[-1]["sites"], old["stages"]["split"]["sites"])


def test_fresh_gaussian_checks():
    rows = json.loads(Path("runs/vector/gaussian-check.json").read_text())
    assert len(rows) == 10
    for r in rows:
        fit = json.loads(
            Path(
                f"runs/regimes/d{r['d']}/{round(10 * r['k']) - 1:02d}/result.json"
            ).read_text()
        )
        assert fit["test"]["cost"] == r["original"]
        for check in [r, r["fresh_sobol"]]:
            v = check["samples"]
            assert np.mean(v) == pytest.approx(check["mean"])
            assert np.std(v, ddof=1) / np.sqrt(len(v)) == pytest.approx(check["se"])


def test_docs_links_math_and_svg():
    root = Path("docs")
    ET.parse(root / "figures/flow.svg")
    for p in root.glob("*.md"):
        text = p.read_text()
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if not link.startswith("https://"):
                assert (p.parent / link.split("#")[0]).exists(), (p, link)
        # Protect TeX escape characters from GitHub's Markdown preprocessing.
        assert "$" not in re.sub(r"\$`[^`\n]+`\$", "", text), p
        assert text.count("```") % 2 == 0
