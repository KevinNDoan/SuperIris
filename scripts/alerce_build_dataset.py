#!/usr/bin/env python3
import argparse
import os
import time
from typing import List, Tuple, Optional, Set

import pandas as pd
from tqdm import tqdm

from alerce.core import Alerce

from download_stamps import download_stamp_triplet, stamp_available


def sample_objects(
    alerce: Alerce,
    classifier: str,
    class_names: List[str],
    min_prob: float,
    limit: int,
) -> pd.DataFrame:
    """Query ALeRCE for objects by classifier and class with a minimum probability.

    Falls back to returning an empty dataframe if the server rejects unsupported params.
    """
    dfs: List[pd.DataFrame] = []
    for cname in class_names:
        # Try multiple pages to gather enough
        collected = []
        for page in range(1, 11):
            try:
                df = alerce.query_objects(
                    classifier=classifier,
                    class_name=cname,
                    probability=min_prob,
                    page=page,
                    page_size=min(limit, 1000),
                    format="pandas",
                )
                if df is None or len(df) == 0:
                    break
                collected.append(df)
                if sum(len(x) for x in collected) >= limit:
                    break
            except Exception:
                # fallback: no prob filter
                try:
                    df = alerce.query_objects(
                        classifier=classifier,
                        class_name=cname,
                        page=page,
                        page_size=min(limit, 1000),
                        format="pandas",
                    )
                    if df is None or len(df) == 0:
                        break
                    if "probability" in df.columns:
                        df = df.sort_values("probability", ascending=False)
                        df = df[df["probability"] >= min_prob]
                    if len(df) == 0:
                        break
                    collected.append(df)
                    if sum(len(x) for x in collected) >= limit:
                        break
                except Exception:
                    break
        if collected:
            dfs.append(pd.concat(collected, ignore_index=True))
    if not dfs:
        return pd.DataFrame()
    out = pd.concat(dfs, ignore_index=True)
    if "probability" in out.columns:
        out = out.sort_values("probability", ascending=False)
    if len(out) > limit:
        out = out.head(limit)
    return out


def sample_positive_oids(alerce: Alerce, min_prob: float, limit: int) -> List[str]:
    # Try multiple strategies with decreasing thresholds
    strategies = [
        # High confidence stamp classifier
        lambda: sample_objects(
            alerce=alerce,
            classifier="stamp_classifier",
            class_names=["SN", "supernova"],
            min_prob=min_prob,
            limit=limit,
        ),
        # Lower threshold stamp classifier
        lambda: sample_objects(
            alerce=alerce,
            classifier="stamp_classifier", 
            class_names=["SN", "supernova"],
            min_prob=max(0.7, min_prob - 0.2),
            limit=limit,
        ),
        # Light curve classifier SN subtypes
        lambda: sample_objects(
            alerce=alerce,
            classifier="lc_classifier",
            class_names=["SNIa", "SNIbc", "SNII", "SLSN"],
            min_prob=max(0.6, min_prob - 0.3),
            limit=limit,
        ),
        # Even lower threshold
        lambda: sample_objects(
            alerce=alerce,
            classifier="stamp_classifier",
            class_names=["SN", "supernova"],
            min_prob=0.5,
            limit=limit,
        ),
    ]
    
    for strategy in strategies:
        try:
            df = strategy()
            if df is not None and len(df) > 0:
                oids = list(pd.unique(df.get("oid", pd.Series([], dtype=str))))
                if oids:
                    print(f"Found {len(oids)} positive OIDs with strategy")
                    return oids[:limit]
        except Exception as e:
            print(f"Strategy failed: {e}")
            continue
    
    print("All strategies failed for positive samples")
    return []


def sample_negative_oids(alerce: Alerce, min_prob: float, limit: int) -> List[str]:
    strategies = [
        # High confidence bogus
        lambda: sample_objects(
            alerce=alerce,
            classifier="stamp_classifier",
            class_names=["bogus", "asteroid"],
            min_prob=min_prob,
            limit=limit,
        ),
        # Lower threshold
        lambda: sample_objects(
            alerce=alerce,
            classifier="stamp_classifier",
            class_names=["bogus", "asteroid"],
            min_prob=max(0.7, min_prob - 0.2),
            limit=limit,
        ),
        # Even lower
        lambda: sample_objects(
            alerce=alerce,
            classifier="stamp_classifier",
            class_names=["bogus", "asteroid"],
            min_prob=0.5,
            limit=limit,
        ),
    ]
    
    for strategy in strategies:
        try:
            df = strategy()
            if df is not None and len(df) > 0:
                oids = list(pd.unique(df.get("oid", pd.Series([], dtype=str))))
                if oids:
                    print(f"Found {len(oids)} negative OIDs with strategy")
                    return oids[:limit]
        except Exception as e:
            print(f"Strategy failed: {e}")
            continue
    
    print("All strategies failed for negative samples")
    return []


def get_viable_detection(alerce: Alerce, oid: str, skip_check: bool = False, check_timeout: int = 4) -> pd.Series | None:
    """Return a detection row that has at least the difference stamp available.

    Tries from earliest to latest.
    """
    try:
        det = alerce.query_detections(oid, format="pandas", sort="mjd")
        if det is None or len(det) == 0:
            return None
        # Try earliest-first, then reverse order
        for frame in (det, det.iloc[::-1]):
            for _, row in frame.iterrows():
                candid = str(row.get("candid"))
                if not candid:
                    continue
                if skip_check or stamp_available(oid, candid, stamp_type="difference", timeout=check_timeout):
                    return row
        return None
    except Exception:
        return None


def build_manifest(
    output_dir: str,
    positives: List[str],
    negatives: List[str],
    rate_limit_s: float,
    skip_check: bool,
    check_timeout: float,
    csv_path: Optional[str] = None,
    append_stream: bool = False,
    write_every: int = 10,
) -> pd.DataFrame:
    alerce = Alerce()
    records: List[dict] = []

    os.makedirs(output_dir, exist_ok=True)
    stamps_root = os.path.join(output_dir, "stamps")
    os.makedirs(stamps_root, exist_ok=True)

    # If streaming appends are enabled, build a seen set to avoid dup writes
    seen_keys: Set[Tuple[str, str]] = set()
    header_written = False
    if append_stream and csv_path is not None and os.path.exists(csv_path):
        try:
            prev_keys = pd.read_csv(csv_path, usecols=["oid", "candid"])  # type: ignore[arg-type]
            for _, r in prev_keys.iterrows():
                seen_keys.add((str(r["oid"]), str(r["candid"])) )
            header_written = True
        except Exception:
            header_written = False

    def flush_buffer(buffer: List[dict]) -> None:
        nonlocal header_written
        if not buffer or csv_path is None:
            return
        df_chunk = pd.DataFrame.from_records(buffer)
        write_header = not header_written or not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        df_chunk.to_csv(csv_path, mode="a", index=False, header=write_header)
        header_written = True

    buffer_rows: List[dict] = []

    for label, oids in [(1, positives), (0, negatives)]:
        for oid in tqdm(oids, desc=f"downloading label={label}"):
            det = get_viable_detection(alerce, oid, skip_check=skip_check, check_timeout=int(check_timeout))
            if det is None:
                continue
            candid = str(det.get("candid"))
            if candid is None:
                continue
            try:
                triplet = download_stamp_triplet(
                    oid=oid,
                    candid=candid,
                    output_dir=stamps_root,
                    timeout=60,
                )
            except Exception as e:
                print(f"Failed to download {oid}/{candid}: {e}")
                # skip missing or failed stamps
                continue

            row = {
                "oid": oid,
                "candid": candid,
                "label": label,
                "science_path": triplet["science"],
                "template_path": triplet["template"],
                "difference_path": triplet["difference"],
                "mjd": det.get("mjd"),
                "fid": det.get("fid"),
                "ra": det.get("ra"),
                "dec": det.get("dec"),
                "magpsf": det.get("magpsf"),
                "sigmapsf": det.get("sigmapsf"),
                "isdiffpos": det.get("isdiffpos"),
                "rb": det.get("rb"),
            }

            if append_stream and csv_path is not None:
                key = (oid, candid)
                if key not in seen_keys:
                    seen_keys.add(key)
                    buffer_rows.append(row)
                    if len(buffer_rows) >= write_every:
                        flush_buffer(buffer_rows)
                        buffer_rows.clear()
            else:
                records.append(row)
            if rate_limit_s > 0:
                time.sleep(rate_limit_s)

    # Final flush for streaming buffer
    if append_stream and csv_path is not None and buffer_rows:
        flush_buffer(buffer_rows)
        buffer_rows.clear()

    df = pd.DataFrame.from_records(records)
    return df


def main():
    parser = argparse.ArgumentParser(description="Build ZTF cutout triplet dataset via ALeRCE")
    parser.add_argument("--output-dir", required=True, help="Output directory for data and CSV")
    parser.add_argument("--samples-pos", type=int, default=500)
    parser.add_argument("--samples-neg", type=int, default=500)
    parser.add_argument("--min-prob", type=float, default=0.9, help="Min class prob for selection")
    parser.add_argument("--rate-limit-s", type=float, default=0.0, help="Sleep between downloads")
    parser.add_argument("--skip-availability-check", action="store_true", help="Do not probe stamp availability (faster, risk of missing)")
    parser.add_argument("--oids-csv", type=str, default=None, help="Path to CSV with columns oid,candid,label to bypass object queries")
    parser.add_argument("--check-timeout", type=float, default=3.0, help="Seconds for stamp availability check")
    parser.add_argument("--append", action="store_true", help="Append to existing dataset.csv instead of overwriting")
    args = parser.parse_args()

    # Fast path: if user provides OIDs/CANDIDs/labels, skip ALeRCE object search
    if args.oids_csv is not None:
        df = pd.read_csv(args.oids_csv)
        required = {"oid", "candid", "label"}
        if not required.issubset(set(df.columns)):
            raise ValueError(f"{args.oids_csv} must have columns: oid,candid,label")
        os.makedirs(args.output_dir, exist_ok=True)
        stamps_root = os.path.join(args.output_dir, "stamps")
        os.makedirs(stamps_root, exist_ok=True)
        rows = []
        for _, r in tqdm(df.iterrows(), total=len(df), desc="downloading from oids-csv"):
            oid = str(r["oid"]).strip()
            candid = str(r["candid"]).strip()
            label = int(r["label"])
            try:
                triplet = download_stamp_triplet(oid=oid, candid=candid, output_dir=stamps_root, timeout=20)
            except Exception:
                continue
            rows.append({
                "oid": oid,
                "candid": candid,
                "label": label,
                "science_path": triplet["science"],
                "template_path": triplet["template"],
                "difference_path": triplet["difference"],
            })
        manifest = pd.DataFrame(rows)
    else:
        alerce = Alerce()

        pos_oids = sample_positive_oids(alerce, min_prob=args.min_prob, limit=args.samples_pos * 2)
        pos_oids = pos_oids[: args.samples_pos]
        neg_oids = sample_negative_oids(alerce, min_prob=args.min_prob, limit=args.samples_neg * 2)
        neg_oids = neg_oids[: args.samples_neg]

        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, "dataset.csv")
        manifest = build_manifest(
            output_dir=args.output_dir,
            positives=pos_oids,
            negatives=neg_oids,
            rate_limit_s=args.rate_limit_s,
            skip_check=args.skip_availability_check,
            check_timeout=args.check_timeout,
            csv_path=csv_path,
            append_stream=args.append,
            write_every=10,
        )

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "dataset.csv")
    if args.append:
        # After streaming, append any remaining rows and report size
        if len(manifest) > 0:
            try:
                existing = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
            except Exception:
                existing = False
            manifest.to_csv(csv_path, mode="a", index=False, header=not existing)
        try:
            cur = pd.read_csv(csv_path)
            # Drop duplicates
            if {"oid", "candid"}.issubset(set(cur.columns)):
                cur = cur.drop_duplicates(subset=["oid", "candid"], keep="first")
                cur.to_csv(csv_path, index=False)
            print(f"Wrote manifest (stream-append): {csv_path} total {len(cur)} rows (+{len(manifest)})")
        except Exception:
            print(f"Wrote manifest (stream-append): {csv_path}")
    else:
        manifest.to_csv(csv_path, index=False)
        print(f"Wrote manifest: {csv_path} with {len(manifest)} rows")


if __name__ == "__main__":
    main()

