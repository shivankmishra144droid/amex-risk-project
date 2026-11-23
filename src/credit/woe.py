"""Part 5: WoE binning + IV for every credit feature, fitted on TRAIN customers only.

Run: uv run python -m src.credit.woe   (order: make credit-all); restartable

Memory: the feature table is read one column at a time, so peak memory stays
at a few hundred MB regardless of the 1,085 features.

Conventions (checked in a smoke test before this was written):
- optbinning's WoE = ln(%non-default / %default): HIGHER WoE = SAFER. So in the
  Part 6 logistic regression every WoE coefficient should be NEGATIVE.
- transform() must use metric_missing="empirical"; the default maps missing to
  WoE 0 and silently drops the missing-value signal (D_77_last: 47% missing,
  Missing-bin WoE -0.50).

Pass bars:
5.1 every feature attempted; failures <= 1% (reasons logged); no infinite WoE.
5.2 for 20 features, IV and WoE recomputed in pandas from the TRANSFORMED train
    column match the binning table to 1e-6 (what Part 6 consumes, missing included).
5.3 every feature with IV > 0.5: bins fitted on the fit fold, IV computed on the
    val fold (both train); ratio in [0.8, 1.25]. Holdout untouched throughout.
5.4 shortlist: IV >= 0.1, stable (if checked), pairwise |corr(WoE)| <= 0.8 on a
    100k train sample, higher-IV feature kept; size reported.
"""

import hashlib
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from optbinning import OptimalBinning

from src.common.config import load_config
from src.common.io import report, resolve
from src.common.seed import set_seed
from src.credit import artifacts as A
from src.credit.artifacts import Artifacts
from src.credit.data import FIT, TRAIN, VAL, CreditData

warnings.filterwarnings("ignore")


def binning_dtype(d: CreditData, f: str) -> str:
    """optbinning's dtype: every category (text or numeric-coded) is binned as categorical."""
    return "numerical" if d.schema.kind(f) == "numeric" else "categorical"


def _input(x: np.ndarray, dtype: str) -> np.ndarray:
    return x.astype(object) if dtype == "categorical" else x


def binning_settings(w: dict, dtype: str) -> dict:
    """Everything passed to OptimalBinning besides name and dtype. The cache
    fingerprint hashes this same dict, so a new setting can't be missed."""
    return {"min_bin_size": w["min_bin_size"],
            "monotonic_trend": w["monotonic_trend"] if dtype == "numerical" else None}


def fit_binning(f: str, dtype: str, x, y, w: dict) -> OptimalBinning:
    ob = OptimalBinning(name=f, dtype=dtype, **binning_settings(w, dtype))
    ob.fit(_input(x, dtype), y)
    return ob


def woe(ob: OptimalBinning, x) -> np.ndarray:
    """WoE of `x` under a fitted binning. Missing values get the Missing bin's own WoE
    (optbinning's default would map them to 0 and drop that signal)."""
    return ob.transform(_input(x, ob.dtype), metric="woe", metric_missing="empirical").astype(float)


def iv_from_woe_column(w: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Recompute IV (and max WoE error) from a transformed column alone.

    Rows sharing a WoE value form one bin; WoE_rec = ln(%good / %bad).
    """
    df = pd.DataFrame({"w": w, "y": y})
    g = df.groupby("w")["y"].agg(bad="sum", n="count")
    g["good"] = g["n"] - g["bad"]
    # Floor at 1e-9 so a tiny bin with no goods/bads in a fold doesn't give log(0).
    pg = (g["good"] / g["good"].sum()).clip(lower=1e-9)
    pb = (g["bad"] / g["bad"].sum()).clip(lower=1e-9)
    woe_rec = np.log(pg / pb)
    iv = float(((pg - pb) * woe_rec).sum())
    return iv, float(np.abs(woe_rec - g.index.to_numpy()).max())


def fingerprint(d: CreditData, w: dict, features_path) -> str:
    """What a saved binning was fitted on: bin settings, the exact train customers and
    labels, and the feature table version. A cached binning is reused only if it matches."""
    h = hashlib.sha256()
    h.update(repr([binning_settings(w, t) for t in ("numerical", "categorical")]).encode())
    h.update("|".join(d.ids[d.rows(*TRAIN)]).encode())
    h.update(d.y(*TRAIN).tobytes())
    st = resolve(features_path).stat()
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def fit_all(d: CreditData, w: dict, fp: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5.1: fit every feature (reusing saved binnings with the same fingerprint),
    return IV summary + long bin table."""
    bdir = resolve(w["binnings_dir"])
    bdir.mkdir(parents=True, exist_ok=True)
    rows, tables = [], []
    t0 = time.time()
    y = d.y(*TRAIN)
    for i, f in enumerate(d.names, 1):
        path = bdir / f"{f}.pkl"
        rec = pickle.loads(path.read_bytes()) if path.exists() else None
        if rec is None or rec.get("fingerprint") != fp:
            try:
                ob = fit_binning(f, binning_dtype(d, f), d.column(f, *TRAIN), y, w)
                bt = ob.binning_table.build()
                rec = {"ob": ob, "status": ob.status, "error": None, "table": bt}
            except Exception as e:  # logged, counted against the 1% bar
                rec = {"ob": None, "status": "FAILED", "error": repr(e)[:300], "table": None}
            rec["fingerprint"] = fp
            path.write_bytes(pickle.dumps(rec))
        bt = rec["table"]
        if bt is not None:
            body = bt.drop(index="Totals")
            tables.append(body.assign(feature=f).reset_index(names="bin_index"))
            miss_iv = float(body.loc[body["Bin"].astype(str) == "Missing", "IV"].sum())
            rows.append({"feature": f, "dtype": binning_dtype(d, f), "status": rec["status"],
                         "iv": float(bt.loc["Totals", "IV"]),
                         "n_bins": int((body["Count"] > 0).sum()),
                         "missing_iv_share": miss_iv / max(float(bt.loc["Totals", "IV"]), 1e-12),
                         "max_bin_iv_share": float(body["IV"].max()) / max(float(bt.loc["Totals", "IV"]), 1e-12),
                         "error": None})
        else:
            rows.append({"feature": f, "dtype": binning_dtype(d, f), "status": "FAILED", "iv": np.nan,
                         "n_bins": 0, "missing_iv_share": np.nan, "max_bin_iv_share": np.nan,
                         "error": rec["error"]})
        if i % 50 == 0 or i == len(d.names):
            print(f"  binned {i}/{len(d.names)} ({time.time() - t0:.0f}s)", flush=True)
    iv = pd.DataFrame(rows).sort_values("iv", ascending=False, ignore_index=True)
    long = pd.concat(tables, ignore_index=True)
    long["Bin"] = long["Bin"].astype(str)
    return iv, long


def load_binning(w: dict, f: str) -> OptimalBinning:
    return pickle.loads((resolve(w["binnings_dir"]) / f"{f}.pkl").read_bytes())["ob"]


def check_recompute(d: CreditData, iv: pd.DataFrame, w: dict, seed: int) -> dict:
    """5.2: IV/WoE recomputed from the transformed train column vs the binning table."""
    ok = iv[iv.status != "FAILED"]
    fixed = [f for f in w["known_traps"] if f in set(ok.feature)]
    missing_traps = sorted(set(w["known_traps"]) - set(fixed))
    rest = ok[~ok.feature.isin(fixed)].sample(w["recompute_features"] - len(fixed), random_state=seed)
    out = []
    for f in fixed + rest.feature.tolist():
        ob = load_binning(w, f)
        iv_rec, woe_err = iv_from_woe_column(woe(ob, d.column(f, *TRAIN)), d.y(*TRAIN))
        iv_tab = float(ok.loc[ok.feature == f, "iv"].iloc[0])
        out.append({"feature": f, "iv_table": iv_tab, "iv_recomputed": iv_rec,
                    "iv_abs_diff": abs(iv_rec - iv_tab), "max_woe_abs_diff": woe_err})
    df = pd.DataFrame(out)
    passed = ((df.iv_abs_diff < 1e-6) & (df.max_woe_abs_diff < 1e-6)).all()
    return {"passed": passed, "table": df, "missing_traps": missing_traps}


def check_stability(d: CreditData, iv: pd.DataFrame, w: dict) -> pd.DataFrame:
    """5.3: for IV > threshold, fit bins on the fit fold, measure IV on the val fold."""
    y_fit, y_chk = d.y(FIT), d.y(VAL)
    flagged = iv[(iv.iv > w["stable_iv_threshold"]) & (iv.status != "FAILED")].feature.tolist()
    rows = []
    t0 = time.time()
    for i, f in enumerate(flagged, 1):
        ob = fit_binning(f, binning_dtype(d, f), d.column(f, FIT), y_fit, w)
        iv_fit = float(ob.binning_table.build().loc["Totals", "IV"])
        iv_chk, _ = iv_from_woe_column(woe(ob, d.column(f, VAL)), y_chk)
        rows.append({"feature": f, "iv_fit": iv_fit, "iv_check": iv_chk, "ratio": iv_chk / iv_fit})
        if i % 50 == 0 or i == len(flagged):
            print(f"  stability {i}/{len(flagged)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    lo, hi = w["stability_ratio"]
    df["stable"] = df.ratio.between(lo, hi)
    return df


def shortlist(d: CreditData, iv: pd.DataFrame, stab: pd.DataFrame, w: dict, seed: int) -> tuple[pd.DataFrame, float]:
    """5.4: IV >= min, stable, then greedy correlation filter in IV order on a train sample."""
    unstable = set(stab.loc[~stab.stable, "feature"])
    cands = iv[(iv.iv >= w["shortlist_min_iv"]) & (iv.status != "FAILED")
               & ~iv.feature.isin(unstable)].feature.tolist()
    rng = np.random.default_rng(seed)
    n_train = int(d.rows(*TRAIN).sum())
    idx = rng.choice(n_train, size=min(w["corr_sample"], n_train), replace=False)
    kept, cols = [], []
    for f in cands:
        v = woe(load_binning(w, f), d.column(f, *TRAIN))[idx].astype(np.float32)
        if np.std(v) == 0:
            continue
        if cols:
            M = np.vstack(cols)
            r = np.abs(((M - M.mean(1, keepdims=True)) @ (v - v.mean()))
                       / (M.std(1) * v.std() * len(v)))
            if r.max() > w["shortlist_max_corr"]:
                continue
        kept.append(f)
        cols.append(v)
    M = np.vstack(cols)
    C = np.corrcoef(M)
    np.fill_diagonal(C, 0)
    sl = iv[iv.feature.isin(kept)].reset_index(drop=True)
    return sl, float(np.abs(C).max())


def main() -> int:
    cfg = load_config("credit")
    c, w = cfg["credit"], cfg["woe"]
    seed = set_seed(cfg)
    art = Artifacts(cfg)

    d = CreditData(cfg)
    n_train = int(d.rows(*TRAIN).sum())
    print(f"train customers {n_train:,}, features {len(d.names)}")

    iv, long = fit_all(d, w, fingerprint(d, w, c["features"]))
    iv.to_csv(art.table(A.WOE_IV), index=False)
    long.to_csv(art.table(A.WOE_BINS), index=False)
    n_fail = int((iv.status == "FAILED").sum())
    inf_woe = int(np.isinf(pd.to_numeric(long["WoE"], errors="coerce")).sum())

    rec = check_recompute(d, iv, w, seed)
    rec["table"].to_csv(art.dir(A.WOE) / "recompute_check.csv", index=False)

    stab = check_stability(d, iv, w)
    stab.to_csv(art.table(A.WOE_STABILITY), index=False)

    sl, max_corr = shortlist(d, iv, stab, w, seed)
    sl.to_csv(art.table(A.WOE_SHORTLIST), index=False)

    bands = pd.cut(iv.iv, [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                   labels=["useless <0.02", "weak 0.02-0.1", "medium 0.1-0.3",
                           "strong 0.3-0.5", "suspicious >0.5"], right=False)
    band_counts = bands.value_counts().reindex(bands.cat.categories).to_dict()

    print("IV bands:", band_counts)
    print(f"failed: {n_fail}  inf WoE: {inf_woe}  recompute max IV diff: {rec['table'].iv_abs_diff.max():.2e}")
    print(f"stability: {len(stab)} checked, ratio {stab.ratio.min():.3f}..{stab.ratio.max():.3f}, "
          f"unstable: {stab.loc[~stab.stable, 'feature'].tolist()[:15]}")
    print(f"shortlist: {len(sl)} features, max pairwise |corr| {max_corr:.3f}")
    print(sl.head(25)[["feature", "iv", "n_bins", "missing_iv_share"]].to_string(index=False))

    return report(art.metrics_file(A.WOE), {
        "5.1_fail_share_ok": n_fail <= w["max_fail_share"] * len(d.names),
        "5.1_no_infinite_woe": inf_woe == 0,
        "5.2_known_traps_binned": not rec["missing_traps"],
        "5.2_recompute_matches": rec["passed"],
        "5.3_all_flagged_stable": stab.stable.all(),
        "5.4_shortlist_iv_ok": (sl.iv >= w["shortlist_min_iv"]).all(),
        "5.4_shortlist_corr_ok": max_corr <= w["shortlist_max_corr"] + 1e-6,
    }, {
        "train_customers": n_train, "features": len(d.names),
        "failed": iv.loc[iv.status == "FAILED", ["feature", "error"]].to_dict("records"),
        "iv_bands": {k: int(v) for k, v in band_counts.items()},
        "recompute_max_iv_diff": float(rec["table"].iv_abs_diff.max()),
        "recompute_max_woe_diff": float(rec["table"].max_woe_abs_diff.max()),
        "stability_checked": int(len(stab)),
        "stability_ratio_min": float(stab.ratio.min()), "stability_ratio_max": float(stab.ratio.max()),
        "unstable": stab.loc[~stab.stable, "feature"].tolist(),
        "shortlist_size": int(len(sl)), "shortlist_max_abs_corr": max_corr,
        "shortlist": sl[["feature", "iv"]].to_dict("records"),
        "top10_iv": iv.head(10)[["feature", "iv"]].to_dict("records"),
    })


if __name__ == "__main__":
    sys.exit(main())
