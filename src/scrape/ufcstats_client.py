from __future__ import annotations

from dataclasses import dataclass
import time

from bs4 import BeautifulSoup
import requests
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, Route, sync_playwright


@dataclass(slots=True)
class UFCStatsClientConfig:
    headless: bool = True
    timeout_ms: int = 60000
    ready_delay_ms: int = 250
    challenge_wait_ms: int = 12000
    retries: int = 3


class UFCStatsClient:
    """Tiny browser-backed client for UFCStats pages.

    The site currently serves a browser challenge to plain HTTP clients, so we
    fetch through Playwright and wait for known selectors on each page type.
    """

    def __init__(self, config: UFCStatsClientConfig | None = None) -> None:
        self.config = config or UFCStatsClientConfig()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._session: requests.Session | None = None

    def __enter__(self) -> "UFCStatsClient":
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.config.headless)
        self._context = self._browser.new_context()
        self._context.route("**/*", self._route_resource)
        self._page = self._context.new_page()
        self._page.set_default_timeout(self.config.timeout_ms)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._page is not None:
            self._page.close()
        if self._context is not None:
            self._context.close()
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()

    @property
    def page(self) -> Page:
        if self._page is None:
            raise RuntimeError("UFCStatsClient must be used as a context manager")
        return self._page

    @property
    def session(self) -> requests.Session:
        if self._session is None:
            raise RuntimeError("UFCStats session is not ready")
        return self._session

    @staticmethod
    def _route_resource(route: Route) -> None:
        if route.request.resource_type in {"image", "font", "media", "stylesheet"}:
            route.abort()
            return
        route.continue_()

    @staticmethod
    def _selector_present(html: str, selector: str) -> bool:
        return BeautifulSoup(html, "html.parser").select_one(selector) is not None

    @staticmethod
    def _looks_like_challenge(html: str) -> bool:
        return "Checking your browser" in html or "<title>Loading" in html

    def _refresh_session_from_context(self) -> None:
        if self._context is None:
            raise RuntimeError("Browser context is not initialized")
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        for cookie in self._context.cookies():
            session.cookies.set(
                cookie["name"],
                cookie["value"],
                domain=cookie.get("domain"),
                path=cookie.get("path"),
            )
        self._session = session

    def _browser_fetch_html(self, url: str, ready_selector: str) -> str:
        self.page.goto(url, wait_until="domcontentloaded", timeout=self.config.timeout_ms)
        first_html = self.page.content()
        if self._looks_like_challenge(first_html):
            self.page.wait_for_timeout(self.config.challenge_wait_ms)
        self.page.wait_for_selector(
            ready_selector,
            state="attached",
            timeout=self.config.timeout_ms,
        )
        if self.config.ready_delay_ms:
            self.page.wait_for_timeout(self.config.ready_delay_ms)
        html = self.page.content()
        self._refresh_session_from_context()
        return html

    def fetch_html(self, url: str, ready_selector: str) -> str:
        last_err: Exception | None = None
        for attempt in range(1, self.config.retries + 1):
            try:
                if self._session is None:
                    return self._browser_fetch_html(url, ready_selector)
                html = self.session.get(url, timeout=self.config.timeout_ms / 1000).text
                if self._looks_like_challenge(html):
                    html = self._browser_fetch_html(url, ready_selector)
                elif not self._selector_present(html, ready_selector):
                    html = self._browser_fetch_html(url, ready_selector)
                return html
            except Exception as err:  # pragma: no cover - browser/network variability
                last_err = err
                time.sleep(min(attempt, 3))
        raise RuntimeError(f"Could not fetch {url}") from last_err
