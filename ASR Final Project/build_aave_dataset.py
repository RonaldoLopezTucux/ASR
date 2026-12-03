"""Build a curated AAVE finetuning dataset from the Whisper-small CORAAL benchmark.

Selects ~4,500 utterances from results_whisper-small.csv weighted by error-rate,
AAVE density, and region balance; downloads & validates audio in parallel; pushes a
HuggingFace DatasetDict (train/test) with a speaker-disjoint split to the user's
account.

Resumable from HuggingFace: on re-run we read the existing dataset's sentence_ids
and skip them. Periodic checkpoint pushes every PUSH_EVERY successful downloads
mean a crash loses at most that many utterances of progress. The manifest CSV is
also written incrementally so it always reflects what's actually on disk.

Usage:
    python build_aave_dataset.py \\
        --csv outputs/metrics/results_whisper-small.csv \\
        --hf_repo <user>/coraal-aave-whisper-finetune \\
        --hf_token $HF_TOKEN \\
        [--n_train 4000] [--n_test 500] [--seed 42] [--workers 16] \\
        [--push_every 500] [--debug]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from tqdm import tqdm

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

PUSH_EVERY = 500

# ----------------------------------------------------------------------------
# AAVE detection (matches ASR_Deep_Analysis_CORAAL.ipynb cell 37, with the
# expanded 13-item vocab the user specified).
# ----------------------------------------------------------------------------

PRONOUNS = r"(?:he|she|it|they|we|you|i)"

RE_COPULA_DROP = re.compile(
    rf"\b{PRONOUNS}\s+(?:\w+ing\b|at\b|in\b|on\b|here\b|there\b)", re.I
)
RE_HAB_BE = re.compile(
    r"(?<!\w)(?:don't|do not|always|usually|sometimes|they|we|he|she|you|i)\s+be\s+\w+",
    re.I,
)
RE_HAB_BE_FB = re.compile(r"\s+be\s+\w+ing\b", re.I)
RE_NEG_CONCORD = re.compile(
    r"\b(?:don't|dont|aint|ain't|never|no)\s+\w+\s+(?:nothing|nobody|nowhere|none|no\s+\w+)\b",
    re.I,
)
RE_ING_REDUC = re.compile(r"\b\w{3,}in'\b", re.I)

AAVE_VOCAB = {
    "ain't", "aint", "y'all", "yall", "finna", "tryna", "imma",
    "wanna", "gotta", "bout", "cuz", "lemme", "gimme",
}

AAVE_FLAG_COLS = [
    "has_copula_deletion",
    "has_habitual_be",
    "has_negative_concord",
    "has_ing_reduction",
    "ref_has_aave_vocab",
]


def has_copula_deletion(s: str) -> bool:
    return bool(RE_COPULA_DROP.search(s or ""))


def has_habitual_be(s: str) -> bool:
    if not s:
        return False
    return bool(RE_HAB_BE.search(s) or RE_HAB_BE_FB.search(s))


def has_negative_concord(s: str) -> bool:
    return bool(RE_NEG_CONCORD.search(s or ""))


def has_ing_reduction(s: str) -> bool:
    return bool(RE_ING_REDUC.search(s or ""))


def ref_has_aave_vocab(s: str) -> bool:
    if not s:
        return False
    toks = set(re.findall(r"[a-z']+", s.lower()))
    return bool(toks & AAVE_VOCAB)


def aave_features_for_row(ref: str) -> dict:
    return {
        "has_copula_deletion": has_copula_deletion(ref),
        "has_habitual_be": has_habitual_be(ref),
        "has_negative_concord": has_negative_concord(ref),
        "has_ing_reduction": has_ing_reduction(ref),
        "ref_has_aave_vocab": ref_has_aave_vocab(ref),
    }


def compute_aave_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add AAVE feature flag columns idempotently."""
    needed = AAVE_FLAG_COLS + ["aave_density"]
    if all(c in df.columns for c in needed):
        return df
    refs = df["ref"].fillna("").astype(str)
    feats = pd.DataFrame([aave_features_for_row(r) for r in refs], index=df.index)
    df = pd.concat([df.drop(columns=[c for c in AAVE_FLAG_COLS if c in df.columns]), feats], axis=1)
    df["aave_density"] = df[AAVE_FLAG_COLS].sum(axis=1).astype(int)
    return df


def feature_names_for_row(row: pd.Series) -> str:
    """Return pipe-joined names of AAVE features present, e.g. 'habitual_be|copula_deletion'."""
    names = []
    if row.get("has_copula_deletion"):
        names.append("copula_deletion")
    if row.get("has_habitual_be"):
        names.append("habitual_be")
    if row.get("has_negative_concord"):
        names.append("negative_concord")
    if row.get("has_ing_reduction"):
        names.append("ing_reduction")
    if row.get("ref_has_aave_vocab"):
        names.append("aave_vocab")
    return "|".join(names)


# ----------------------------------------------------------------------------
# Selection / scoring
# ----------------------------------------------------------------------------

def _minmax(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def add_priority_score(df: pd.DataFrame) -> pd.DataFrame:
    """priority = 0.50*norm(WER) + 0.30*norm(aave_density) + 0.20*region_balance_weight."""
    df = df.copy()
    counts = df["split"].value_counts()
    inv = 1.0 / counts.astype(float)
    inv_norm = (inv / inv.sum()).to_dict()
    region_w = df["split"].map(inv_norm).astype(float)
    region_w = _minmax(region_w)

    wer_n = _minmax(df["WER"].astype(float))
    dens_n = _minmax(df["aave_density"].astype(float))
    df["priority_score"] = 0.50 * wer_n + 0.30 * dens_n + 0.20 * region_w
    return df


def _stratified_topk(pool: pd.DataFrame, n: int, key: str = "split") -> pd.DataFrame:
    """Pick `n` rows from `pool`, stratified by `key` proportional to pool counts,
    selecting top priority_score within each stratum."""
    if len(pool) == 0 or n <= 0:
        return pool.iloc[0:0]
    counts = pool[key].value_counts()
    total = int(counts.sum())
    targets = {k: max(1, int(round(n * v / total))) for k, v in counts.items()}
    # Adjust to hit n exactly
    diff = n - sum(targets.values())
    keys_sorted = list(counts.index)
    i = 0
    while diff != 0 and keys_sorted:
        k = keys_sorted[i % len(keys_sorted)]
        if diff > 0:
            targets[k] += 1
            diff -= 1
        elif targets[k] > 1:
            targets[k] -= 1
            diff += 1
        i += 1
        if i > 10_000:
            break
    chunks = []
    for k, t in targets.items():
        sub = pool[pool[key] == k].nlargest(t, "priority_score")
        chunks.append(sub)
    out = pd.concat(chunks, ignore_index=False)
    if len(out) > n:
        out = out.nlargest(n, "priority_score")
    return out


def hold_out_test_speakers(
    df: pd.DataFrame, n_test: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle speakers (seeded), accumulate enough to cover ~n_test utterances with
    region coverage, return (test_pool_rows, remaining_rows)."""
    rng = np.random.default_rng(seed)
    speakers = df["speaker"].dropna().unique().tolist()
    rng.shuffle(speakers)
    held: list[str] = []
    accum = 0
    regions_seen: set[str] = set()
    target_regions = set(df["split"].unique())
    # Speakers ranked secondarily by mean priority so we don't accidentally hold out
    # only the cleanest utterances.
    spk_priority = df.groupby("speaker")["priority_score"].mean().to_dict() if "priority_score" in df.columns else {}
    for spk in speakers:
        spk_rows = df[df["speaker"] == spk]
        held.append(spk)
        accum += len(spk_rows)
        regions_seen |= set(spk_rows["split"].unique())
        if accum >= n_test * 1.5 and regions_seen >= target_regions:
            break
    test_pool = df[df["speaker"].isin(held)]
    remaining = df[~df["speaker"].isin(held)]
    return test_pool, remaining


def select_split(
    pool: pd.DataFrame, n: int, aave_frac: float = 0.80
) -> pd.DataFrame:
    """Split target into AAVE-rich (aave_density>=1) and SE (aave_density==0) buckets."""
    n_aave = int(round(n * aave_frac))
    n_se = n - n_aave
    aave_pool = pool[pool["aave_density"] >= 1]
    se_pool = pool[pool["aave_density"] == 0]
    if len(aave_pool) < n_aave:
        # Backfill from SE if AAVE pool is short.
        n_se += n_aave - len(aave_pool)
        n_aave = len(aave_pool)
    if len(se_pool) < n_se:
        n_se = len(se_pool)
    aave_sel = _stratified_topk(aave_pool, n_aave)
    se_sel = _stratified_topk(se_pool, n_se)
    return pd.concat([aave_sel, se_sel], ignore_index=False)


# ----------------------------------------------------------------------------
# Audio download / validation
# ----------------------------------------------------------------------------

@dataclass
class DownloadResult:
    sentence_id: str
    path: Path | None
    ok: bool
    err: str = ""


def _download_one(
    url: str,
    dest: Path,
    hf_headers: dict,
    timeout: int = 30,
    max_attempts: int = 3,
    retry_sleep: float = 2.0,
) -> DownloadResult:
    """Download `url` to `dest`, reusing the file if already valid.

    Skip rule: if `dest` exists and `sf.info()` succeeds, we return ok=True without
    hitting the network. Otherwise we stream-download with chunked writes and retry
    up to `max_attempts` times, sleeping `retry_sleep` seconds between attempts.
    """
    sid = dest.name

    # Reuse existing local file if it validates.
    if dest.exists() and dest.stat().st_size > 0:
        try:
            sf.info(str(dest))
            return DownloadResult(sid, dest, True)
        except Exception:
            dest.unlink(missing_ok=True)

    last_err = ""
    for attempt in range(max_attempts):
        try:
            resp = requests.get(url, headers=hf_headers, timeout=timeout, stream=True)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}"
            else:
                with open(dest, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                try:
                    info = sf.info(str(dest))
                    if info.frames > 0:
                        return DownloadResult(sid, dest, True)
                    last_err = "empty audio"
                except Exception as e:
                    last_err = f"sf.info failed: {str(e)[:80]}"
                dest.unlink(missing_ok=True)
        except Exception as e:
            last_err = str(e)[:120]
        if attempt < max_attempts - 1:
            time.sleep(retry_sleep)
    return DownloadResult(sid, None, False, last_err)


def _append_manifest(rows_list: list, manifest_path: Path, keep_cols: list[str]) -> None:
    """Append a batch of completed rows to the manifest CSV (header on first write)."""
    if not rows_list:
        return
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows_list)
    cols = [c for c in keep_cols if c in df.columns]
    write_header = not manifest_path.exists()
    df[cols].to_csv(manifest_path, mode="a", index=False, header=write_header)


def parallel_download(
    rows: pd.DataFrame,
    audio_dir: Path,
    hf_headers: dict,
    workers: int,
    push_every: int,
    manifest_path: Path,
    keep_cols: list[str],
    on_checkpoint=None,
) -> pd.DataFrame:
    """Download every row's audio_url in parallel, writing the manifest incrementally
    and triggering `on_checkpoint(completed_so_far, n_saved)` every push_every successes.

    Returns a DataFrame of rows that downloaded successfully (with audio_path filled).
    """
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = rows.reset_index(drop=True).copy()

    completed_rows: list[pd.Series] = []
    pending_for_manifest: list[pd.Series] = []
    n_saved = 0
    n_failed = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {}
        for idx, row in rows.iterrows():
            sid = str(row["sentence_id"])
            dest = audio_dir / sid
            if not sid.lower().endswith(".wav"):
                dest = audio_dir / (sid + ".wav")
            fut = ex.submit(_download_one, row["audio_url"], dest, hf_headers)
            futures[fut] = idx

        for fut in tqdm(as_completed(futures), total=len(futures), desc="audio"):
            idx = futures[fut]
            r: DownloadResult = fut.result()
            if not r.ok:
                n_failed += 1
                continue
            row = rows.iloc[idx].copy()
            row["audio_path"] = str(r.path)
            completed_rows.append(row)
            pending_for_manifest.append(row)
            n_saved += 1

            if push_every > 0 and n_saved % push_every == 0:
                _append_manifest(pending_for_manifest, manifest_path, keep_cols)
                pending_for_manifest = []
                if on_checkpoint is not None:
                    completed_df = pd.DataFrame(completed_rows).reset_index(drop=True)
                    on_checkpoint(completed_df, n_saved)

    # Flush any remaining batch to manifest.
    _append_manifest(pending_for_manifest, manifest_path, keep_cols)

    print(f"[audio] kept {n_saved}/{len(rows)} after download/validation ({n_failed} failed)")
    if len(completed_rows) == 0:
        return pd.DataFrame(columns=list(rows.columns) + ["audio_path"])
    return pd.DataFrame(completed_rows).reset_index(drop=True)


# ----------------------------------------------------------------------------
# HuggingFace dataset packaging
# ----------------------------------------------------------------------------

def build_hf_dataset(manifest: pd.DataFrame):
    """Convert manifest DataFrame into a DatasetDict with the schema in the plan."""
    from datasets import Audio, Dataset, DatasetDict, Features, Value

    feats = Features({
        "audio": Audio(sampling_rate=16000),
        "sentence": Value("string"),
        "sentence_id": Value("string"),
        "region": Value("string"),
        "speaker": Value("string"),
        "aave_features": Value("string"),
        "aave_density": Value("int32"),
        "wer_baseline": Value("float32"),
        "priority_score": Value("float32"),
    })

    def to_records(df: pd.DataFrame) -> dict:
        return {
            "audio": df["audio_path"].astype(str).tolist(),
            "sentence": df["ref"].astype(str).tolist(),
            "sentence_id": df["sentence_id"].astype(str).tolist(),
            "region": df["split"].astype(str).tolist(),
            "speaker": df["speaker"].astype(str).tolist(),
            "aave_features": df["aave_features"].astype(str).tolist(),
            "aave_density": df["aave_density"].astype("int32").tolist(),
            "wer_baseline": df["WER"].astype("float32").tolist(),
            "priority_score": df["priority_score"].astype("float32").tolist(),
        }

    train_df = manifest[manifest["train_or_test"] == "train"]
    test_df = manifest[manifest["train_or_test"] == "test"]
    train_ds = Dataset.from_dict(to_records(train_df), features=feats)
    test_ds = Dataset.from_dict(to_records(test_df), features=feats)
    return DatasetDict({"train": train_ds, "test": test_ds})


def _build_combined_dataset(new_rows: pd.DataFrame, existing_train, existing_test):
    """Build a DatasetDict that appends `new_rows` to the existing HF splits.

    With datasets==2.14.7 there is no native append mode for push_to_hub, so to
    truly append we load the existing splits at startup, concatenate the new rows,
    and push the combined result. Empty splits are handled gracefully.
    """
    from datasets import DatasetDict, concatenate_datasets

    new_dd = build_hf_dataset(new_rows)
    train = new_dd["train"]
    test = new_dd["test"]

    if existing_train is not None and len(existing_train) > 0:
        train = concatenate_datasets([existing_train, train]) if len(train) > 0 else existing_train
    if existing_test is not None and len(existing_test) > 0:
        test = concatenate_datasets([existing_test, test]) if len(test) > 0 else existing_test

    return DatasetDict({"train": train, "test": test})


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, type=Path, help="Path to results_whisper-small.csv")
    p.add_argument("--hf_repo", required=True, help="HuggingFace dataset repo, e.g. user/coraal-aave-finetune")
    p.add_argument("--hf_token", required=True, help="HuggingFace write token")
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--debug", action="store_true", help="Cap total at 50 utterances")
    p.add_argument("--audio_dir", type=Path, default=Path("outputs") / "coraal_audio")
    p.add_argument("--manifest_path", type=Path, default=Path("outputs") / "metrics" / "finetune_manifest.csv")
    p.add_argument("--private", action="store_true", default=True, help="Push as private dataset")
    p.add_argument("--push_every", type=int, default=PUSH_EVERY,
                   help="Push a checkpoint to HF every N successful downloads")
    return p.parse_args()


def print_summary(manifest: pd.DataFrame) -> None:
    train = manifest[manifest["train_or_test"] == "train"]
    test = manifest[manifest["train_or_test"] == "test"]

    print("\n" + "=" * 70)
    print("DATASET BUILD SUMMARY")
    print("=" * 70)

    print("\n[Region distribution]")
    region_table = pd.crosstab(manifest["split"], manifest["train_or_test"], margins=True)
    print(region_table.to_string())

    print("\n[AAVE feature breakdown]")
    feat_breakdown = pd.DataFrame({
        col: [int(train[col].sum()), int(test[col].sum())]
        for col in AAVE_FLAG_COLS if col in manifest.columns
    }, index=["train", "test"]).T
    if not feat_breakdown.empty:
        feat_breakdown["train_pct"] = (feat_breakdown["train"] / max(len(train), 1) * 100).round(1)
        feat_breakdown["test_pct"] = (feat_breakdown["test"] / max(len(test), 1) * 100).round(1)
        print(feat_breakdown.to_string())

    print("\n[Speaker counts]")
    train_spk = set(train["speaker"])
    test_spk = set(test["speaker"])
    overlap = train_spk & test_spk
    print(f"  train speakers: {len(train_spk)}")
    print(f"  test speakers:  {len(test_spk)}")
    print(f"  total:          {len(train_spk | test_spk)}")
    print(f"  overlap:        {len(overlap)} (must be 0)")

    print("\n[Priority score quantiles]")
    q = manifest["priority_score"].quantile([0.10, 0.50, 0.90])
    print(f"  p10 = {q.loc[0.10]:.3f}  p50 = {q.loc[0.50]:.3f}  p90 = {q.loc[0.90]:.3f}")
    print("=" * 70 + "\n")


def main() -> int:
    args = parse_args()
    push_every = args.push_every

    if not args.csv.exists():
        print(f"[ERROR] CSV not found: {args.csv}", file=sys.stderr)
        return 2

    print(f"[1/6] Loading {args.csv} ...")
    try:
        df = pd.read_csv(args.csv, on_bad_lines="skip")
    except Exception as e:
        print(f"[ERROR] failed to read CSV: {e}", file=sys.stderr)
        return 2
    df = df[df["model"].astype(str) == "whisper-small"].copy()
    df = df.dropna(subset=["ref", "audio_url", "speaker", "split", "sentence_id"]).reset_index(drop=True)
    df["WER"] = pd.to_numeric(df["WER"], errors="coerce").fillna(1.0).clip(0.0, 4.0)
    print(f"      {len(df)} usable rows")

    print("[2/6] Computing AAVE features (idempotent) ...")
    df = compute_aave_features(df)

    print("[3/6] Scoring + speaker-disjoint split ...")
    df = add_priority_score(df)

    n_train = args.n_train
    n_test = args.n_test
    if args.debug:
        n_train, n_test = 40, 10
        print("      [DEBUG] n_train=40, n_test=10")

    test_pool, train_pool = hold_out_test_speakers(df, n_test=n_test, seed=args.seed)
    test_sel = select_split(test_pool, n_test, aave_frac=0.80)
    train_sel = select_split(train_pool, n_train, aave_frac=0.80)

    train_sel = train_sel.assign(train_or_test="train")
    test_sel = test_sel.assign(train_or_test="test")
    selected = pd.concat([train_sel, test_sel], ignore_index=False).reset_index(drop=True)

    overlap = set(train_sel["speaker"]) & set(test_sel["speaker"])
    assert not overlap, f"Speaker overlap detected: {overlap}"

    print(f"      train={len(train_sel)}  test={len(test_sel)}  speakers_overlap={len(overlap)}")

    # ------------------------------------------------------------------
    # [4/6] Resume from HF + parallel download with incremental manifest
    # ------------------------------------------------------------------
    print(f"[4/6] Downloading audio (workers={args.workers}, push_every={push_every}) ...")

    existing_train = None
    existing_test = None
    already_done: set[str] = set()
    try:
        from datasets import load_dataset
        existing_train = load_dataset(args.hf_repo, token=args.hf_token, split="train")
        already_done = set(map(str, existing_train["sentence_id"]))
        print(f"[resume] found {len(already_done)} train rows already on HF — skipping")
        try:
            existing_test = load_dataset(args.hf_repo, token=args.hf_token, split="test")
            test_ids = set(map(str, existing_test["sentence_id"]))
            already_done |= test_ids
            print(f"[resume] found {len(test_ids)} test rows already on HF")
        except Exception:
            existing_test = None
    except Exception:
        already_done = set()

    if already_done:
        sample = list(already_done)[:3]
        print(f"[resume] sample skipped sentence_ids: {sample}")

    selected["sentence_id"] = selected["sentence_id"].astype(str)
    before_filter = len(selected)
    selected = selected[~selected["sentence_id"].isin(already_done)].reset_index(drop=True)
    print(f"[resume] skipping {before_filter - len(selected)} already-done rows "
          f"({len(selected)} to download this run)")

    if len(selected) == 0:
        print("[info] nothing to download — all selected rows already on HF.")
        return 0

    # Pre-compute pipe-joined feature names so the manifest can be written incrementally.
    selected["aave_features"] = selected.apply(feature_names_for_row, axis=1)

    keep_cols_manifest = [
        "sentence_id", "speaker", "split", "aave_features", "aave_density",
        "WER", "priority_score", "audio_path", "audio_url", "ref", "train_or_test",
    ] + AAVE_FLAG_COLS

    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    hf_headers = {"Authorization": f"Bearer {args.hf_token}"} if args.hf_token else {}

    def on_checkpoint(completed_df: pd.DataFrame, n_saved: int) -> None:
        try:
            ds = _build_combined_dataset(completed_df, existing_train, existing_test)
            ds.push_to_hub(
                args.hf_repo,
                token=args.hf_token,
                private=args.private,
                commit_message=f"checkpoint: {n_saved} utterances saved",
            )
            print(f"[checkpoint] pushed {n_saved} rows to HF")
        except Exception as e:
            print(f"[WARN] checkpoint push failed at n={n_saved}: {e}", file=sys.stderr)

    selected_completed = parallel_download(
        selected,
        audio_dir=args.audio_dir,
        hf_headers=hf_headers,
        workers=args.workers,
        push_every=push_every,
        manifest_path=args.manifest_path,
        keep_cols=keep_cols_manifest,
        on_checkpoint=on_checkpoint,
    )

    if len(selected_completed) == 0:
        print("[ERROR] all downloads failed — aborting", file=sys.stderr)
        return 3

    print(f"[5/6] Manifest written incrementally -> {args.manifest_path}")
    print_summary(selected_completed)

    print(f"[6/6] Final push to {args.hf_repo} ...")
    try:
        ds = _build_combined_dataset(selected_completed, existing_train, existing_test)
        ds.push_to_hub(
            args.hf_repo,
            token=args.hf_token,
            private=args.private,
            commit_message=f"final: {len(selected_completed)} new utterances",
        )
        print(f"      done. https://huggingface.co/datasets/{args.hf_repo}")
    except Exception as e:
        print(f"[ERROR] push_to_hub failed: {e}", file=sys.stderr)
        print("        Manifest is saved locally; you can retry by re-running.")
        return 4

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
