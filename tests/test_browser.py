"""Integration tests for BrowserController against the local practice site."""

from pathlib import Path

from naviagent.config import Settings
from naviagent.browser import BrowserController
from naviagent.eval.runner import start_practice_server


def test_browser_flight_search_and_screenshot(tmp_path: Path):
    settings = Settings()
    server, port = start_practice_server(settings.practice_site_dir)
    try:
        url = f"http://127.0.0.1:{port}/flights.html"
        with BrowserController(headless=True, screenshots_dir=tmp_path) as browser:
            nav = browser.open_page(url)
            assert nav["status"] == "ok"
            assert "Flight Search" in nav["title"]

            browser.type_text("#destination", "Delhi")
            browser.select_option("#travel-day", "next Friday")
            browser.click("#search-flights-btn")

            page_data = browser.read_page()
            assert "SpiceJet" in page_data["text"]
            assert "IndiGo" in page_data["text"]
            assert len(page_data["interactive_elements"]) > 0
            assert "id" in page_data["interactive_elements"][0]

            # Test numeric element_id interaction
            dest_el = next(el for el in page_data["interactive_elements"] if el["selector"] == "#destination")
            browser.type_text(element_id=dest_el["id"], text="Goa")
            assert len(browser.screenshot_bytes()) > 0

            shot = browser.screenshot("flights.png")
            assert Path(shot["path"]).exists()
    finally:
        server.shutdown()
        server.server_close()
