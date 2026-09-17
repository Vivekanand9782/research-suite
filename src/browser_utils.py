"""Browser detection, automation, and stealth helpers for paper agent."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from threading import Lock
from typing import Any

from async_utils import _safe_print
from ssrf_policy import UnsafeURLError, _validate_public_url


def _silent_exception_handler(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    message = str(context.get("message") or "")
    if "Task was destroyed but it is pending" in message:
        return
    loop.default_exception_handler(context)


try:
    import nodriver as uc
    from nodriver import cdp
    NODRIVER_AVAILABLE = True
except ImportError:
    NODRIVER_AVAILABLE = False
    uc = None
    cdp = None


def _find_chromium_executable() -> str | None:
    """Return the best installed Chromium-family executable, or ``None``.

    Full headed payloads are preferred over headless shells. Playwright cache
    revisions are sorted newest-first so stale payloads do not win merely due
    to filesystem iteration order.
    """
    configured = (
        os.environ.get("PAPER_AGENT_BROWSER_EXECUTABLE")
        or os.environ.get("BROWSER_EXECUTABLE_PATH")
    )
    system_candidates = [
        configured,
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    home = Path.home()

    def _revision(candidate: Any) -> int:
        match = re.search(r"chromium(?:_headless_shell)?-(\d+)", str(candidate))
        return int(match.group(1)) if match else -1

    full_candidates: list[Path] = []
    for pattern in (
        "Library/Caches/ms-playwright/chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
        "Library/Caches/ms-playwright/chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium",
        "Library/Caches/ms-playwright/chromium-*/chrome-linux*/chrome",
        ".cache/ms-playwright/chromium-*/chrome-linux*/chrome",
    ):
        full_candidates.extend(home.glob(pattern))
    full_candidates.sort(key=_revision, reverse=True)

    headless_candidates: list[Path] = []
    for pattern in (
        "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac*/chrome-headless-shell",
        ".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell",
    ):
        headless_candidates.extend(home.glob(pattern))
    headless_candidates.sort(key=_revision, reverse=True)

    candidates = system_candidates + [
        str(candidate) for candidate in full_candidates + headless_candidates
    ]
    for candidate in candidates:
        expanded = Path(candidate).expanduser() if candidate else None
        if expanded and expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)
    return None


_BROWSER_EXECUTABLE = _find_chromium_executable()
_BROWSER_SUPPORTS_HEADED = bool(
    _BROWSER_EXECUTABLE
    and "headless_shell" not in Path(_BROWSER_EXECUTABLE).name
    and "chrome-headless-shell" not in Path(_BROWSER_EXECUTABLE).name
)

# nodriver does not expose the request interception needed to guarantee that
# attacker-controlled subresources cannot reach private IPs. Playwright is the
# only browser fallback enabled by the downloader's SSRF policy.
NODRIVER_AVAILABLE = False

_NODRIVER_LOCK = Lock()

# Selectors covering ~95% of publisher cookie banners:
_COOKIE_DISMISS_SELECTORS = [
    "#onetrust-accept-btn-handler",
    "button[aria-label='Accept All']",
    "button[aria-label='Accept all']",
    "button[aria-label='Accept All Cookies']",
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
    "#CybotCookiebotDialogBodyButtonAccept",
    "#CybotCookiebotDialogBodyLevelButtonAccept",
    ".qc-cmp2-summary-buttons button[mode='primary']",
    "#didomi-notice-agree-button",
    ".didomi-continue-without-agreeing",
    "#truste-consent-button",
    ".truste-button1",
    "button[data-testid='uc-accept-all-button']",
    "#hs-eu-confirmation-button",
    ".js-cookie-accept",
    ".cookie-accept",
    "#accept-cookie-banner",
    "#cookie-accept",
    "button.accept-cookies",
    ".CookieBanner__button",
    ".cc-allow",
    ".cc-dismiss",
]

_COOKIE_BANNER_JS = """
(() => {
  const selectors = %s;
  for (const sel of selectors) {
    try {
      const el = document.querySelector(sel);
      if (el && (el.offsetParent !== null || el.getClientRects().length)) {
        el.click();
        return 'sel:' + sel;
      }
    } catch (e) {}
  }
  // Text-content fallback (Wiley/Elsevier/etc. sometimes use no stable selector)
  const wanted = [
    'accept all cookies', 'accept all', 'accept cookies', 'i accept',
    'agree', 'got it', 'allow all', 'allow cookies', 'continue', 'ok'
  ];
  const buttons = Array.from(document.querySelectorAll(
    'button, a, [role="button"], input[type="button"], input[type="submit"]'
  ));
  for (const btn of buttons) {
    const txt = ((btn.innerText || btn.value || btn.getAttribute('aria-label') || '') + '').trim().toLowerCase();
    if (!txt) continue;
    if (wanted.some(w => txt === w || txt.startsWith(w))) {
      try { btn.click(); return 'text:' + txt.slice(0, 40); } catch (e) {}
    }
  }
  return null;
})()
""" % json.dumps(_COOKIE_DISMISS_SELECTORS)


async def _dismiss_cookie_banner_nodriver(page: Any) -> bool:
    """Try to click any visible cookie consent button so the page can settle.
    Returns True if a button was clicked."""
    try:
        result = await page.evaluate(_COOKIE_BANNER_JS)
        return bool(result)
    except Exception:
        return False


async def _extract_cookies(url: str) -> list[dict[str, Any]]:
    browser = None
    try:
        try:
            url = _validate_public_url(url)
        except UnsafeURLError:
            return []
        # Check if nodriver is available
        if not NODRIVER_AVAILABLE:
            _safe_print(
                f"[!] nodriver not installed. Cannot use Cloudflare bypass for {url}"
            )
            return []

        # Headless browsers trip Cloudflare's fingerprinting; keep it headful unless strictly headless.
        is_headless = bool(os.getenv("HEADLESS_ONLY") or os.getenv("NO_HEADED"))
        browser = await uc.start(
            headless=is_headless,
            sandbox=False,
            browser_executable_path=_BROWSER_EXECUTABLE,
        )
        page = await browser.get(url)

        # Initial settle so the page paints before we look for banners.
        await asyncio.sleep(3)

        # Some banners load lazily; try to dismiss up to 3 times across 6 seconds.
        for _ in range(3):
            clicked = await _dismiss_cookie_banner_nodriver(page)
            if clicked:
                break
            await asyncio.sleep(2)

        # Now Cloudflare's challenge is unblocked and can finish issuing cf_clearance.
        await asyncio.sleep(15)

        # FIX: nodriver 0.50.1's CookieJar.get_all() crashes on `tab.closed`.
        # Send the underlying CDP command directly instead.
        cookies = await page.send(cdp.storage.get_cookies())

        return [{
            "name": c.name,
            "value": c.value,
            "domain": c.domain,
            "path": c.path,
            "expires": c.expires if c.expires is not None else -1.0,
        } for c in cookies]
    finally:
        if browser is not None:
            try:
                for tab in list(getattr(browser, "tabs", []) or []):
                    try:
                        await asyncio.wait_for(tab.aclose(), timeout=2)
                    except Exception:
                        pass
                try:
                    await asyncio.wait_for(browser.aclose(), timeout=3)
                except Exception:
                    pass
            except Exception:
                pass
            try:
                browser.stop()
            except Exception:
                pass
        try:
            await asyncio.sleep(0.1)
        except Exception:
            pass


def _get_cookies_with_nodriver(url: str) -> list[dict[str, Any]]:
    """Spawn a headed Chrome via nodriver, click any cookie banner, wait for
    Cloudflare clearance, and return the page's cookies. Serialised across
    threads via _NODRIVER_LOCK so only one browser window opens at a time."""
    with _NODRIVER_LOCK:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.set_exception_handler(_silent_exception_handler)
        try:
            return loop.run_until_complete(_extract_cookies(url))
        except Exception as e:
            _safe_print(
                f"      [!] nodriver initialization failed: {type(e).__name__}"
            )
            return []
        finally:
            for _pass in range(3):
                try:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                except Exception:
                    pending = []
                if not pending:
                    break
                for t in pending:
                    try:
                        t.cancel()
                    except Exception:
                        pass
                try:
                    loop.run_until_complete(
                        asyncio.wait(pending, timeout=1.5,
                                     return_when=asyncio.ALL_COMPLETED)
                    )
                except Exception:
                    break
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            try:
                loop.close()
            except Exception:
                pass


# Stealth and browser enhancement (playwright-stealth v2 API)
try:
    from playwright_stealth import Stealth
    _stealth_instance = Stealth()

    def _apply_stealth(page: Any) -> None:
        """Apply stealth evasions to a Playwright page."""
        try:
            _stealth_instance.apply_stealth_sync(page)
        except Exception:
            pass
except ImportError:
    _stealth_instance = None
    _apply_stealth = None


def _dismiss_cookie_banner_playwright(page: Any) -> None:
    """Click any visible cookie consent button on a Playwright page."""
    try:
        page.evaluate(_COOKIE_BANNER_JS)
    except Exception:
        pass
