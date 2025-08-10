#!/usr/bin/env python3
"""
Minimal TNS client to fetch confirmed supernovae metadata.

You need a TNS API key and bot credentials. Set env vars:
  TNS_API_KEY, TNS_BOT_NAME, TNS_BOT_ID

This script writes a CSV with name, ra, dec, discovery date, type.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import requests


TNS_API = "https://www.wis-tns.org/api/get"


def _auth_headers() -> Dict[str, str]:
    key = os.getenv("TNS_API_KEY")
    bot_name = os.getenv("TNS_BOT_NAME")
    bot_id = os.getenv("TNS_BOT_ID")
    if not key or not bot_name or not bot_id:
        raise RuntimeError("Set TNS_API_KEY, TNS_BOT_NAME, TNS_BOT_ID env vars")
    return {
        "User-Agent": json.dumps({"tns_id": int(bot_id), "type": "bot", "name": bot_name}),
        "Accept": "application/json",
    }


def tns_search(start_date: str, end_date: str) -> List[Dict[str, Any]]:
    params = {
        "api_key": os.getenv("TNS_API_KEY"),
        "format": "json",
        "data": json.dumps(
            {
                "class": ["SN"],
                "public": "all",
                "date_start": start_date,
                "date_end": end_date,
                "num_page": 100,
                "page": 1,
            }
        ),
    }
    r = requests.post(TNS_API + "/search", headers=_auth_headers(), data=params, timeout=60)
    r.raise_for_status()
    res = r.json()
    objs = res.get("data", {}).get("reply", [])
    out: List[Dict[str, Any]] = []
    for o in objs:
        name = o.get("objname")
        ra = o.get("radeg")
        dec = o.get("decdeg")
        disc = o.get("discoverydate")
        typ = o.get("objtype")
        out.append({"name": name, "ra": ra, "dec": dec, "discoverydate": disc, "type": typ})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    p.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = tns_search(args.start_date, args.end_date)
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()

