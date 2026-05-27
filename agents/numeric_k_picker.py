"""
numeric_k_picker.py
====================
Pure-Python implementation of the FCM k-picking criteria C1-C5.
No LLM. Deterministic. Free. Byte-reproducible across runs.

Drop-in alternative to agents/fcm_k_picker.py. Same return shape so the
orchestrator can swap between them.

Inputs per varname (under data/out_fcm/<varname>/):
  - <varname>_dfMeanMemb.csv      mean & median membership vs k
  - <varname>_cluster_sizes.csv   (NEW) per-cluster observation counts
                                    per k, written by the modified
                                    fcmeans.R sweep. Long format:
                                    k,cluster_id,n.

Algorithm (matches the criteria in the agent prompt):
  C1  Filter out any k where min(cluster_size) < min_cluster_size.
      If cluster_sizes.csv is missing, skip C1 and warn.
  C4  Exclude k=4 from the candidate pool.
  C2  best_memb = max(mean_membership) over the C1+C4 survivors.
      in_band = (best_memb - this_memb) / best_memb * 100 <= tolerance_pct.
      DEFAULT pick = the k where best_memb occurs.
  C5(a) Override the default if there is a clear in-band local max at a
      higher k (this_memb > previous_memb AND > next_memb, with
      this_memb > previous_memb by at least uptick_threshold).
  C5(b) If every k from best_k up to centres_max is in-band (sustained
      plateau), walk to the highest in-band k.

Tunable parameters are exposed as function args / CLI flags so you can
calibrate without editing code.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class KProposal:
    """Same shape as agents/fcm_k_picker.KProposal, so the orchestrator
    can use either picker interchangeably."""
    varname: str
    k: int
    confidence: str           # "high" | "medium" | "low"
    reasoning: str


def _parse_membership(path: Path) -> dict[int, float]:
    """Parse <varname>_dfMeanMemb.csv -> {k: mean_membership}.
    Row 1: header. Row 2: mean. Row 3: median (ignored).
    """
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)         # ["Metrics", "4", "5", ..., "20"]
        mean_row = next(reader)       # ["mean membership", "0.864", ...]
    ks = [int(x) for x in header[1:]]
    membs = [float(x) for x in mean_row[1:]]
    return dict(zip(ks, membs))


def _parse_cluster_sizes(path: Path) -> dict[int, list[int]]:
    """Parse <varname>_cluster_sizes.csv -> {k: [n_cluster1, n_cluster2, ...]}.
    Returns {} if the file does not exist (C1 will be skipped with a
    warning)."""
    if not path.is_file():
        return {}
    sizes: dict[int, list[int]] = {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            k = int(row["k"])
            n = int(row["n"])
            sizes.setdefault(k, []).append(n)
    return sizes


def cluster_sizes_for_k(varname: str, out_fcm_root, k: int) -> list[int]:
    """Public helper: return sorted cluster sizes for one varname at one k.

    Reads <out_fcm_root>/<varname>/<varname>_cluster_sizes.csv (produced by
    fcmeans.R during the optimization sweep). Returns [] if the file or
    the specific k is missing.

    Used by the orchestrator and GUI to preview what an override would
    look like before the user commits to it.
    """
    path = Path(out_fcm_root) / varname / f"{varname}_cluster_sizes.csv"
    all_sizes = _parse_cluster_sizes(path)
    return sorted(all_sizes.get(int(k), []))


def pick_k_for_varname(
    varname: str,
    out_fcm_root: Path,
    centres_min: int = 4,
    centres_max: int = 20,
    tolerance_pct: float = 1.5,
    min_cluster_size: int = 3,
    uptick_threshold: float = 0.0,
) -> KProposal:
    """Apply C1-C5 deterministically to one varname's sweep outputs.

    Parameters
    ----------
    varname            : the variable name (also the subfolder name).
    out_fcm_root       : path to data/out_fcm/.
    centres_min/max    : the k range that was swept.
    tolerance_pct      : C2 in-band threshold, percent relative drop.
                          Default 1.5. Tighten to 1.0 for stricter picks,
                          loosen to 2.5 or higher for more permissive.
    min_cluster_size   : C1 threshold. A k is rejected if any cluster
                          has fewer than this many observations.
    uptick_threshold   : C5(a) minimum absolute rise to count as an
                          uptick (vs. noise). Default 0 = any rise
                          counts; raise to e.g. 0.001 if you want to
                          ignore tiny fluctuations.
    """
    var_dir = Path(out_fcm_root) / varname
    memb_csv = var_dir / f"{varname}_dfMeanMemb.csv"
    sizes_csv = var_dir / f"{varname}_cluster_sizes.csv"

    if not memb_csv.is_file():
        raise FileNotFoundError(f"missing membership table: {memb_csv}")

    memb = _parse_membership(memb_csv)
    sizes = _parse_cluster_sizes(sizes_csv)
    have_sizes = bool(sizes)

    # ---- C4: exclude k=4 -----------------------------------------------
    pool = {k: m for k, m in memb.items() if centres_min < k <= centres_max or k == 5}
    # equivalent to: 5..centres_max (k=4 dropped per C4)
    pool = {k: m for k, m in memb.items() if 5 <= k <= centres_max}

    # ---- C1: degenerate filter -----------------------------------------
    rejected_degenerate: list[int] = []
    if have_sizes:
        clean = {}
        for k, m in pool.items():
            if k not in sizes:
                # No size info for this k -> can't enforce C1; allow.
                clean[k] = m
                continue
            if min(sizes[k]) < min_cluster_size:
                rejected_degenerate.append(k)
            else:
                clean[k] = m
    else:
        # No cluster sizes file. Degrade gracefully: keep everything.
        clean = dict(pool)

    if not clean:
        # All candidates were degenerate. Fall back to allowing k=4 or
        # the least-degenerate option.
        if 4 in memb:
            return KProposal(
                varname=varname,
                k=4,
                confidence="low",
                reasoning=(
                    f"all k in [{centres_min}, {centres_max}] failed C1 "
                    f"(min cluster size < {min_cluster_size}); fell back "
                    f"to k=4 per C4 exception. Review boxplots manually."
                ),
            )
        raise RuntimeError(f"{varname}: every candidate k violates C1; nothing to pick")

    # ---- C2 setup: best_memb, in_band ----------------------------------
    best_k = max(clean, key=lambda k: clean[k])
    best_memb = clean[best_k]
    in_band = {
        k: m for k, m in clean.items()
        if (best_memb - m) / best_memb * 100.0 <= tolerance_pct
    }

    # ---- C5(b): sustained plateau --------------------------------------
    # Definition: every clean k above best_k is also in-band (no gaps).
    higher_clean = sorted(k for k in clean if k > best_k)
    if higher_clean and all(k in in_band for k in higher_clean):
        chosen_k = max(higher_clean)
        drop_at_top = (best_memb - clean[chosen_k]) / best_memb * 100.0
        return KProposal(
            varname=varname,
            k=chosen_k,
            confidence="high",
            reasoning=(
                f"best_memb={best_memb:.4f} at k={best_k}; sustained plateau "
                f"k={best_k}..{chosen_k} all within {tolerance_pct}% "
                f"(top drop {drop_at_top:.2f}%); walked to highest in-band "
                f"k={chosen_k} per C5(b)"
                + (
                    f"; rejected degenerate k={rejected_degenerate}"
                    if rejected_degenerate else ""
                )
                + ("" if have_sizes else "; WARNING: cluster_sizes.csv missing, C1 unchecked")
            ),
        )

    # ---- C5(a): in-band local max uptick at higher k -------------------
    higher_in_band = sorted(k for k in in_band if k > best_k)
    uptick_candidates: list[int] = []
    sorted_clean = sorted(clean)
    for k in higher_in_band:
        # Find immediate predecessor and successor in the clean set
        prev_clean = max((kk for kk in sorted_clean if kk < k), default=None)
        next_clean = min((kk for kk in sorted_clean if kk > k), default=None)
        prev_ok = prev_clean is None or (clean[k] - clean[prev_clean]) >= uptick_threshold
        rises = prev_clean is not None and clean[k] > clean[prev_clean]
        is_local_max = (
            rises
            and prev_ok
            and (next_clean is None or clean[k] >= clean[next_clean])
        )
        if is_local_max:
            uptick_candidates.append(k)

    if uptick_candidates:
        # Walk to the highest valid uptick (more clusters = better, C2).
        chosen_k = max(uptick_candidates)
        return KProposal(
            varname=varname,
            k=chosen_k,
            confidence="medium",
            reasoning=(
                f"best_memb={best_memb:.4f} at k={best_k}; in-band uptick(s) "
                f"at k={uptick_candidates}; walked to highest uptick "
                f"k={chosen_k} ({clean[chosen_k]:.4f}) per C5(a)"
                + (
                    f"; rejected degenerate k={rejected_degenerate}"
                    if rejected_degenerate else ""
                )
                + ("" if have_sizes else "; WARNING: cluster_sizes.csv missing, C1 unchecked")
            ),
        )

    # ---- Default: stay at best_memb's k --------------------------------
    confidence = "high" if best_memb >= 0.80 else "medium"
    return KProposal(
        varname=varname,
        k=best_k,
        confidence=confidence,
        reasoning=(
            f"best_memb={best_memb:.4f} at k={best_k}; "
            f"no sustained plateau (k>={best_k} not all in-band); "
            f"no in-band upticks; default to best_memb's k"
            + (
                f"; rejected degenerate k={rejected_degenerate}"
                if rejected_degenerate else ""
            )
            + ("" if have_sizes else "; WARNING: cluster_sizes.csv missing, C1 unchecked")
        ),
    )


def propose_k_for_varnames_numeric(
    varnames: list[str],
    out_fcm_root: Path,
    centres_min: int,
    centres_max: int,
    tolerance_pct: float = 1.5,
    min_cluster_size: int = 3,
    uptick_threshold: float = 0.0,
) -> list[KProposal]:
    """Numeric equivalent of agents.fcm_k_picker.propose_k_for_varnames.
    Same return shape so the orchestrator can swap pickers via a flag."""
    out_fcm_root = Path(out_fcm_root).resolve()
    if not out_fcm_root.is_dir():
        raise FileNotFoundError(f"out_fcm_root does not exist: {out_fcm_root}")
    return [
        pick_k_for_varname(
            varname=v,
            out_fcm_root=out_fcm_root,
            centres_min=centres_min,
            centres_max=centres_max,
            tolerance_pct=tolerance_pct,
            min_cluster_size=min_cluster_size,
            uptick_threshold=uptick_threshold,
        )
        for v in varnames
    ]


# ---------------------------------------------------------------------------
# Standalone CLI for testing the picker on existing sweep outputs.
# ---------------------------------------------------------------------------
def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Pure-numeric FCM k-picker. No LLM. Deterministic.",
    )
    parser.add_argument("--varnames", nargs="+", required=True)
    parser.add_argument("--out-root", default="./data/out_fcm")
    parser.add_argument("--centres-min", type=int, default=4)
    parser.add_argument("--centres-max", type=int, default=20)
    parser.add_argument("--tolerance-pct", type=float, default=1.5,
                        help="C2 in-band threshold (relative %% drop, default 1.5)")
    parser.add_argument("--min-cluster-size", type=int, default=3,
                        help="C1 minimum observations per cluster")
    parser.add_argument("--uptick-threshold", type=float, default=0.0,
                        help="C5(a) minimum absolute rise to count")
    args = parser.parse_args()

    proposals = propose_k_for_varnames_numeric(
        varnames=args.varnames,
        out_fcm_root=Path(args.out_root),
        centres_min=args.centres_min,
        centres_max=args.centres_max,
        tolerance_pct=args.tolerance_pct,
        min_cluster_size=args.min_cluster_size,
        uptick_threshold=args.uptick_threshold,
    )

    print(f"\n{'varname':<12} {'k':>3}  {'conf':<7}  reasoning")
    print("-" * 88)
    for p in proposals:
        print(f"{p.varname:<12} {p.k:>3}  {p.confidence:<7}  {p.reasoning}")


if __name__ == "__main__":
    _main()
