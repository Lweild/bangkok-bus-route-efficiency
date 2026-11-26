"""Step 1 - scrape every BMTA bus route with Playwright.

bmta.co.th/bus-lines is a Nuxt (client-rendered) app: the HTML has no route data,
the browser fetches it from /api/car-routes after JavaScript runs. Playwright drives
a real Chromium so we (a) get through the JS app and its cookies, (b) capture the
API responses the page itself makes, and (c) call the same API from inside the page
for the full, un-paginated list of each service type.

Output: data/raw/bmta_routes.json  (list of raw route dicts, as returned by BMTA)
"""
import json
from urllib.parse import quote

from playwright.sync_api import sync_playwright

from config import BMTA_BUS_LINES_URL, BMTA_ROUTES_JSON

FETCH_ALL_JS = """
async (type) => {
  const r = await fetch('/api/car-routes?type=' + encodeURIComponent(type) + '&n=1000');
  return await r.json();
}
"""


def scrape(headless: bool = True) -> list[dict]:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page(locale="th-TH")

        # The page asks for the list of service types on load; wait for that response.
        with page.expect_response(lambda r: "/api/car-routes/types" in r.url, timeout=60_000) as resp_info:
            page.goto(BMTA_BUS_LINES_URL, wait_until="domcontentloaded")
        types = resp_info.value.json()["data"]
        print(f"service types: {types}")

        routes: list[dict] = []
        for t in types:
            payload = page.evaluate(FETCH_ALL_JS, t)
            data = payload["data"]
            items = data["items"]
            if len(items) != data["total"]:
                raise RuntimeError(f"type {t!r}: got {len(items)} of {data['total']} routes")
            print(f"  {t}: {len(items)} routes")
            routes.extend(items)

        browser.close()

    # A route may appear under more than one type; keep one copy per BMTA id.
    unique = {r["id"]: r for r in routes}
    return sorted(unique.values(), key=lambda r: r["id"])


def main() -> None:
    routes = scrape()
    BMTA_ROUTES_JSON.write_text(json.dumps(routes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(routes)} routes -> {BMTA_ROUTES_JSON}")


if __name__ == "__main__":
    main()
