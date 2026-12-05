"""Capture GUI screenshots on the simulator demo (for documentation and the paper).

    python scripts/gui_screenshots.py --out docs/figures/gui

Starts the app headless, drives it with a local Chrome through Playwright
(``pip install playwright``; uses the installed Chrome, no browser download),
and saves one PNG per stage: import, align, design, analyses.
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_healthy(url: str, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(f"{url}/_stcore/health", timeout=2).read() == b"ok":
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("GUI did not start")


def main() -> None:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("docs/figures/gui"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    app = Path(__file__).resolve().parents[1] / "precisionwear" / "gui" / "app.py"
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false",
                             "--theme.base", "light", "--client.toolbarMode", "minimal"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_healthy(url)
        with sync_playwright() as p:
            page = p.chromium.launch(channel="chrome").new_page(viewport={"width": 1500, "height": 950},
                                                                device_scale_factor=2)
            page.goto(url)
            idle = lambda: page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=180_000)

            def full_height() -> None:
                """Grow the window to the page's content so nothing is cut at the bottom."""
                h = page.evaluate("""() => Math.max(...[...document.querySelectorAll(
                    '[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main, main')]
                    .map(e => e.scrollHeight))""")
                page.set_viewport_size({"width": 1500, "height": int(min(max(h, 950), 4000))})
                page.wait_for_timeout(800)

            def shot(name: str) -> None:
                full_height()
                page.screenshot(path=a.out / name)
                page.set_viewport_size({"width": 1500, "height": 950})
                page.wait_for_timeout(400)

            def stage(label: str) -> None:
                page.locator('[data-testid="stSidebar"] label').filter(has_text=label).first.click()
                page.wait_for_timeout(800)
                idle()

            page.get_by_role("button", name="Load demo").click()
            page.wait_for_timeout(1000)
            idle()
            shot("1_import.png")

            stage("3. Align")
            page.get_by_role("button", name="Run alignment").click()
            page.wait_for_timeout(1000)
            idle()
            shot("3_align.png")

            stage("4. Design")
            shot("4_design.png")

            stage("5. Analyses")
            page.get_by_role("button", name="Run", exact=True).click()
            page.wait_for_timeout(1000)
            idle()
            shot("5_analyses.png")
    finally:
        proc.terminate()
        proc.wait(10)
    print("screenshots in", a.out)


if __name__ == "__main__":
    main()
