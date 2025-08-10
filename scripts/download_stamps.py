#!/usr/bin/env python3
from __future__ import annotations

import os
from typing import Dict, Tuple

import requests


ALERCE_STAMP_HTTP = "http://avro.alerce.online/get_stamp"
ALERCE_STAMP_HTTPS = "https://avro.alerce.online/get_stamp"


def _fetch_image_bytes(url: str, timeout: int = 60) -> bytes:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    ctype = r.headers.get("content-type", "")
    if not ctype.startswith("image/"):
        raise requests.HTTPError(f"Unexpected content-type {ctype} for {url}")
    return r.content


def _build_url(base: str, oid: str, candid: str, img_type: str) -> str:
    return f"{base}?oid={oid}&candid={candid}&format=png&type={img_type}"


def _try_fetch_both_schemes(oid: str, candid: str, img_type: str, timeout: int) -> bytes:
    # Try HTTPS first, then HTTP
    for base in (ALERCE_STAMP_HTTPS, ALERCE_STAMP_HTTP):
        try:
            return _fetch_image_bytes(_build_url(base, oid, candid, img_type), timeout=timeout)
        except Exception:
            continue
    raise requests.HTTPError(f"Failed to fetch stamp {img_type} for {oid}/{candid}")


def download_stamp_triplet(oid: str, candid: str, output_dir: str, timeout: int = 60) -> Dict[str, str]:
    """Download science/template/difference PNG stamps for a given (oid, candid).

    Returns dict with local file paths for the three images.
    """
    base_dir = os.path.join(output_dir, oid, candid)
    science_path = os.path.join(base_dir, "science.png")
    template_path = os.path.join(base_dir, "template.png")
    difference_path = os.path.join(base_dir, "difference.png")

    # Fetch all three first; only write to disk if all succeed
    fetched: Dict[str, bytes] = {}
    for img_type in ("science", "template", "difference"):
        fetched[img_type] = _try_fetch_both_schemes(oid, candid, img_type, timeout=timeout)

    os.makedirs(base_dir, exist_ok=True)
    with open(science_path, "wb") as f:
        f.write(fetched["science"])
    with open(template_path, "wb") as f:
        f.write(fetched["template"])
    with open(difference_path, "wb") as f:
        f.write(fetched["difference"])

    return {"science": science_path, "template": template_path, "difference": difference_path}


def stamp_available(oid: str, candid: str, stamp_type: str = "difference", timeout: int = 3) -> bool:
    """Lightweight availability check for a single stamp.

    Uses a streaming GET and immediately closes without saving to disk.
    """
    # Try HTTPS then HTTP, using HEAD first for speed
    for base in (ALERCE_STAMP_HTTPS, ALERCE_STAMP_HTTP):
        url = _build_url(base, oid, candid, stamp_type)
        try:
            r = requests.head(url, timeout=timeout)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
                return True
        except Exception:
            pass
        try:
            r = requests.get(url, timeout=timeout, stream=True)
            ok = r.status_code == 200 and r.headers.get("content-type", "").startswith("image/")
            r.close()
            if ok:
                return True
        except Exception:
            pass
    return False


if __name__ == "__main__":
    # basic manual test (replace with a known OID/CANDID pair if needed)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("oid")
    parser.add_argument("candid")
    parser.add_argument("--out", default="data/ztf_stamps/stamps")
    args = parser.parse_args()
    out = download_stamp_triplet(args.oid, args.candid, args.out)
    print(out)

