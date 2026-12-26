"""Optional browser check. Requires Playwright and Chromium or Chrome."""

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
    chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    browser = pw.chromium.launch(
        executable_path=os.getenv("CHROME", str(chrome) if chrome.exists() else None)
    )
    page = browser.new_page(viewport=dict(width=1100, height=950))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((root / "docs/replay.html").as_uri())
    page.set_default_timeout(3500)
    assert not errors, errors
    if os.getenv("SCREENSHOT"):
        page.evaluate("go(4)")
        page.screenshot(path=os.getenv("SCREENSHOT"), full_page=True)
    for k in ["0.1", "0.2", "0.3", "0.4", "0.5"]:
        page.select_option("#k", k)
        for view in ["all", "zoom"]:
            page.select_option("#view", view)
            assert page.evaluate("""()=>{for(let j=0;j<h.length;j++){go(j);
                if(/NaN|Infinity|undefined/.test(document.querySelector('main').innerHTML))return false;}return true}""")
        page.click("#play")
        page.wait_for_timeout(550)
        assert page.evaluate("i===1")
        page.click("#end")
        assert page.evaluate("i===h.length-1 && !timer")
    for w in [390, 768, 1100]:
        page.set_viewport_size(dict(width=w, height=900))
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    assert not errors, errors
    browser.close()
    print("All replay checks passed")
