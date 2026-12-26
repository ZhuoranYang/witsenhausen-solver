"""Optional browser check and README snapshot. Requires Playwright and Chromium."""

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
    chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    browser = pw.chromium.launch(
        executable_path=os.getenv("CHROME", str(chrome) if chrome.exists() else None)
    )
    page = browser.new_page(
        viewport={"width": 1140, "height": 1024}, device_scale_factor=2
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((root / "docs/mesh.html").as_uri())
    assert page.locator("canvas").count() == 4
    assert not errors, errors
    page.locator("main").screenshot(path=root / "docs/figures/mesh.png")

    def samples():
        return page.evaluate("panels.map(p=>p.toDataURL().length)")

    original = samples()
    assert len(set(original)) == 4
    page.click("#top")
    assert all(x != y for x, y in zip(original, samples()))
    page.click("#reset")
    assert original == samples()
    page.keyboard.press("ArrowRight")
    assert original != samples()
    assert not errors, errors
    browser.close()
    print("Mesh controls passed. Saved docs/figures/mesh.png")
