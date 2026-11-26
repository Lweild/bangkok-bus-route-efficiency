"""Step 2 - download the route geometry behind each BMTA route's Google My Maps link.

Each BMTA route has `link` = a My Maps embed URL with a `mid` (map id). My Maps can
export any public map as KML, which contains the route polylines (outbound/return)
and stop points with coordinates. Several routes share one map, so we download per
unique mid and cache to disk (re-runs skip files already present).

Output: data/raw/kml/<mid>.kml
"""
import json
import re
import time

import requests

from config import BMTA_ROUTES_JSON, KML_DIR, MYMAPS_KML_URL

MID_RE = re.compile(r"[?&]mid=([^&]+)")


def extract_mid(link: str | None) -> str | None:
    m = MID_RE.search(link or "")
    return m.group(1) if m else None


def main() -> None:
    routes = json.loads(BMTA_ROUTES_JSON.read_text(encoding="utf-8"))
    mids = sorted({mid for r in routes if (mid := extract_mid(r.get("link")))})
    print(f"{len(routes)} routes -> {len(mids)} unique My Maps")

    session = requests.Session()
    failed = []
    for i, mid in enumerate(mids, 1):
        out = KML_DIR / f"{mid}.kml"
        if out.exists() and out.stat().st_size > 0:
            continue
        resp = session.get(MYMAPS_KML_URL.format(mid=mid), timeout=60)
        if resp.status_code != 200 or b"<kml" not in resp.content[:500]:
            failed.append((mid, resp.status_code))
            continue
        out.write_bytes(resp.content)
        print(f"  [{i}/{len(mids)}] {mid}  {len(resp.content):,} bytes")
        time.sleep(0.5)  # be polite

    if failed:
        print(f"FAILED {len(failed)}: {failed}")
    print(f"KML files in {KML_DIR}: {len(list(KML_DIR.glob('*.kml')))}")


if __name__ == "__main__":
    main()
