"""Playwright browser controller for NaviAgent (Week 1 foundation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright


class BrowserController:
    """Wraps Playwright sync API with clean, LLM-friendly browser tools."""

    def __init__(
        self,
        headless: bool = True,
        timeout_ms: int = 10_000,
        screenshots_dir: Path | str = "screenshots",
    ) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.screenshots_dir = Path(screenshots_dir)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._element_map: dict[int, str] = {}

    def __enter__(self) -> BrowserController:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Launch Chromium and open an initial page."""
        if self._playwright is not None:
            return
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.headless)
        self._context = self._browser.new_context(viewport={"width": 1280, "height": 800})
        self._page = self._context.new_page()
        self._page.set_default_timeout(self.timeout_ms)

    def close(self) -> None:
        """Close browser and Playwright cleanly."""
        if self._context is not None:
            self._context.close()
            self._context = None
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None
        self._page = None

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("BrowserController is not started. Call start() or use a context manager.")
        return self._page

    def open_page(self, url: str) -> dict[str, Any]:
        """Navigate to a URL and return the page title and current URL."""
        self.page.goto(url, wait_until="domcontentloaded")
        return {
            "status": "ok",
            "url": self.page.url,
            "title": self.page.title(),
        }

    def click(self, selector: str = "", element_id: int | None = None) -> dict[str, Any]:
        """Click an element by numeric element_id (from read_page) or CSS/text selector."""
        locator, resolved = self.resolve_target(selector=selector, element_id=element_id)
        text = self._safe_inner_text(locator)
        locator.click()
        self.page.wait_for_load_state("domcontentloaded")
        return {
            "status": "ok",
            "clicked": resolved,
            "element_text": text,
            "url": self.page.url,
        }

    def type_text(
        self,
        selector: str = "",
        text: str = "",
        clear: bool = True,
        element_id: int | None = None,
    ) -> dict[str, Any]:
        """Type text into an input or textarea element by element_id or selector."""
        locator, resolved = self.resolve_target(selector=selector, element_id=element_id)
        if clear:
            locator.fill(text)
        else:
            locator.type(text)
        return {
            "status": "ok",
            "selector": resolved,
            "typed_length": len(text),
        }

    def select_option(
        self,
        selector: str = "",
        value: str = "",
        element_id: int | None = None,
    ) -> dict[str, Any]:
        """Select an option from a <select> dropdown by value or visible label."""
        locator, resolved = self.resolve_target(selector=selector, element_id=element_id)
        try:
            locator.select_option(value=value)
        except Exception:
            locator.select_option(label=value)
        return {
            "status": "ok",
            "selector": resolved,
            "selected": value,
        }

    def read_page(self, max_chars: int = 4000) -> dict[str, Any]:
        """Read visible page text and a compact list of interactive elements."""
        body_text = self.page.inner_text("body").strip()
        if len(body_text) > max_chars:
            body_text = body_text[:max_chars] + "\n...[truncated]"

        elements = self.get_interactive_elements()
        return {
            "url": self.page.url,
            "title": self.page.title(),
            "text": body_text,
            "interactive_elements": elements,
        }

    def get_interactive_elements(self, limit: int = 50) -> list[dict[str, Any]]:
        """Extract visible interactive controls and assign numeric element_ids."""
        script = """
        (limit) => {
          const nodes = Array.from(document.querySelectorAll('a, button, input, select, textarea'));
          const results = [];
          let nextId = 1;
          for (const el of nodes) {
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden') continue;
            const rect = el.getBoundingClientRect();
            if (rect.width === 0 && rect.height === 0) continue;

            const eid = nextId++;
            el.setAttribute('data-navi-id', String(eid));

            let selector = '';
            if (el.id) selector = '#' + el.id;
            else if (el.dataset && el.dataset.testid) selector = `[data-testid="${el.dataset.testid}"]`;
            else if (el.tagName === 'A' && el.getAttribute('href')) selector = `a[href="${el.getAttribute('href')}"]`;
            else if (el.innerText && el.innerText.trim()) selector = `text=${el.innerText.trim().slice(0, 40)}`;
            else selector = `[data-navi-id="${eid}"]`;

            results.push({
              id: eid,
              tag: el.tagName.toLowerCase(),
              type: el.getAttribute('type') || '',
              selector,
              text: (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '').trim().slice(0, 80)
            });
            if (results.length >= limit) break;
          }
          return results;
        }
        """
        elements = self.page.evaluate(script, limit)
        self._element_map = {el["id"]: f'[data-navi-id="{el["id"]}"]' for el in elements}
        return elements

    def screenshot_bytes(self) -> bytes:
        """Capture the current viewport as PNG bytes for multimodal LLM inspection."""
        return self.page.screenshot(full_page=False)

    def resolve_target(self, selector: str = "", element_id: int | None = None):
        """Resolve an element_id or CSS/text selector into (Locator, selector_str)."""
        if element_id is not None:
            eid = int(element_id)
            mapped = self._element_map.get(eid, f'[data-navi-id="{eid}"]')
            return self.page.locator(mapped).first, mapped
        if not selector:
            raise ValueError("Either 'element_id' or 'selector' must be provided.")
        return self.page.locator(selector).first, selector

    def screenshot(self, filename: str = "screenshot.png") -> dict[str, Any]:
        """Save a screenshot of the current viewport."""
        target = self.screenshots_dir / filename
        self.page.screenshot(path=str(target), full_page=False)
        return {"status": "ok", "path": str(target)}

    def scroll(self, direction: str = "down", pixels: int = 500) -> dict[str, Any]:
        """Scroll the page up or down."""
        delta = pixels if direction == "down" else -pixels
        self.page.evaluate("(d) => window.scrollBy(0, d)", delta)
        return {"status": "ok", "scrolled": direction, "pixels": pixels}

    def go_back(self) -> dict[str, Any]:
        """Navigate back in browser history."""
        self.page.go_back(wait_until="domcontentloaded")
        return {"status": "ok", "url": self.page.url, "title": self.page.title()}

    def _resolve_locator(self, selector: str):
        return self.page.locator(selector).first

    @staticmethod
    def _safe_inner_text(locator) -> str:
        try:
            return locator.inner_text(timeout=1000).strip()[:100]
        except Exception:
            return ""

    def describe_target(self, selector: str = "", element_id: int | None = None) -> dict[str, str]:
        """Return human-readable button text and surrounding container context for approval prompts."""
        locator, resolved = self.resolve_target(selector=selector, element_id=element_id)
        button_text = self._safe_inner_text(locator)
        context_text = ""
        try:
            context_text = locator.evaluate(
                """(el) => {
                    const box = el.closest('.card, tr, form, li, section');
                    const raw = box ? box.innerText : (el.parentElement ? el.parentElement.innerText : '');
                    return (raw || '').replace(/\\s+/g, ' ').trim().slice(0, 180);
                }"""
            )
        except Exception:
            context_text = ""
        return {
            "selector": resolved,
            "element_text": button_text,
            "context": context_text,
            "page_title": self.page.title(),
            "url": self.page.url,
        }
