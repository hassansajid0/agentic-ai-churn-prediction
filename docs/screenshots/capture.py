from pathlib import Path
import time

from playwright.sync_api import sync_playwright

out = Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1.4)
    page = context.new_page()
    page.goto("http://localhost:8501", wait_until="networkidle", timeout=90000)
    time.sleep(4)
    page.screenshot(path=str(out / "01_dashboard_home.png"), full_page=False)
    print("saved home")

    page.get_by_role("button", name="Run agent pipeline").click(timeout=20000)
    page.wait_for_timeout(8000)
    page.screenshot(path=str(out / "02_pipeline_result.png"), full_page=False)
    print("saved pipeline")
    page.mouse.wheel(0, 500)
    time.sleep(1.5)
    page.screenshot(path=str(out / "03_pipeline_result_scrolled.png"), full_page=False)
    print("saved scrolled")

    page.get_by_role("tab", name="Sample overview").click(timeout=15000)
    time.sleep(2)
    page.screenshot(path=str(out / "04_sample_overview.png"), full_page=False)
    print("saved sample")
    browser.close()
print("done")
