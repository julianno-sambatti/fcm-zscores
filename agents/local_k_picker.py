"""
local_k_picker.py
==================
Text-only k-picker that uses a local LLM served by Ollama.

Same return shape as agents/numeric_k_picker.py and agents/fcm_k_picker.py,
so the orchestrator and GUI can swap pickers via a single flag.

No vision. No cloud calls. No API key. The model reads two CSVs as text
(dfMeanMemb and cluster_sizes) and applies the C1-C5 criteria from
the prompt below.

See SETUP_LOCAL_LLM.md for the install walkthrough.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agents.numeric_k_picker import (
    KProposal,
    _parse_cluster_sizes,
    _parse_membership,
)


DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_HOST = "http://localhost:11434"
REQUEST_TIMEOUT_S = 600   # cold-start on CPU can take 30-180s on first call


# ---------------------------------------------------------------------------
# System prompt (C1-C5 criteria + few-shot examples)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are picking the Fuzzy C-Means (FCM) cluster count `k` for a target
variable in a forestry data-science pipeline. You see two tables of
numbers (no plots). Apply these criteria:

(C1) NO DEGENERATE CLUSTERS - HARD CONSTRAINT.
     Reject any k where at least one cluster has fewer than
     min_cluster_size observations (default 3). Such clusters break
     downstream LDA.

(C2) DEFAULT TO best_memb's K. WALK HIGHER ONLY ON EVIDENCE.
     best_memb = max(mean_membership) over k in [5..centres_max] that
     pass C1. In-band set: drop_pct = (best_memb - this_memb)/best_memb*100;
     in_band = drop_pct <= tolerance_pct (default 1.5).
     Default pick = the k where best_memb occurs (usually low). Walk to
     a higher k only via C5.

(C3) MEMBERSHIP IDENTIFIES CANDIDATES, NOT THE WINNER.
     Use the membership table to spot upticks, plateaus, shoulders.

(C4) IGNORE k=4 BY DEFAULT. Only propose k=4 if every higher k fails C1.

(C5) TWO override conditions:
     (a) UPTICK: walk to a higher k k' if k' is a clear in-band local max
         (this_memb > previous_memb AND > next_memb).
     (b) SUSTAINED PLATEAU: walk to highest clean k if every k from
         best_k+1 to centres_max is in-band.


EXPERT CALIBRATION (use these patterns; they reflect actual decisions)
======================================================================
The naive default of "stay at best_memb's k" is usually too conservative.
When the membership curve is broadly flat AND cluster sizes stay clean,
walk MUCH higher than best_memb. More clusters = more discriminative
power for downstream LDA, and a 1-3% membership drop is acceptable.

Example A - QMD-shaped data (broad plateau, walk far higher):
  best_memb at k=6 (~0.832). Membership stays within ~1.5% across
  k=6..20. Cluster sizes at k=14 are all >= 5.
  -> Pick k=14, NOT k=6. The plateau and clean cluster sizes both
  warrant walking high.

Example B - S2DBH-shaped data (same pattern):
  best_memb at k=6. Membership stays within ~1.7% across k=6..16.
  Cluster sizes at k=15 still all >= 12.
  -> Pick k=15, NOT k=6. Same reasoning.

Example C - MTHTLD-shaped data (top of range, take the absolute max):
  best_memb at k=19. k=20 only 0.1% below, both clean.
  -> Pick k=20.

Example D - GVPH_con-shaped data (broad plateau extending to centres_max):
  best_memb at low k. Membership essentially flat (<1% drop) across the
  ENTIRE swept range. Cluster sizes clean throughout.
  -> Pick centres_max. C5(b) plateau in its purest form.

Counter-example - BPH-shaped data (sharp decline, stay low):
  best_memb at k=6 (~0.847). k=7 at -0.8%, k=8 at -1.4%, k=9 at -2.8%
  (out of band).
  -> Pick k=6. Sharp drop = no plateau = default applies.

DECISION HEURISTIC
==================
Before picking k=best_memb's k by default, check:
  1. Are there at least 3 higher k values within ~2% of best_memb?
  2. Do those higher k values pass C1?
If BOTH yes -> walk to the highest such k. Don't default low.
If either no -> default to best_memb's k.


OUTPUT FORMAT
=============
Respond with a single JSON object, no prose, no markdown fences. Schema:

{
  "k": <integer in [centres_min, centres_max]>,
  "confidence": "high" | "medium" | "low",
  "reasoning": "<one-sentence justification citing the numbers>"
}
"""


def _format_varname_data(
    varname: str,
    out_fcm_root: Path,
    centres_min: int,
    centres_max: int,
    tolerance_pct: float,
    min_cluster_size: int,
) -> str:
    var_dir = Path(out_fcm_root) / varname
    memb_csv = var_dir / f"{varname}_dfMeanMemb.csv"
    sizes_csv = var_dir / f"{varname}_cluster_sizes.csv"

    memb = _parse_membership(memb_csv)
    sizes_by_k = _parse_cluster_sizes(sizes_csv)

    lines = [
        f"varname: {varname}",
        f"centres_min: {centres_min}",
        f"centres_max: {centres_max}",
        f"tolerance_pct: {tolerance_pct}",
        f"min_cluster_size: {min_cluster_size}",
        "",
        "MEAN MEMBERSHIP per k:",
        "  k    mean_memb",
    ]
    for k in sorted(memb):
        lines.append(f"  {k:>2}   {memb[k]:.4f}")

    lines.extend([
        "",
        "CLUSTER SIZES per k (sorted ascending):",
        "  k    sizes",
    ])
    if sizes_by_k:
        for k in sorted(sizes_by_k):
            sizes_str = ", ".join(str(n) for n in sorted(sizes_by_k[k]))
            lines.append(f"  {k:>2}   [{sizes_str}]")
    else:
        lines.append("  (cluster_sizes.csv missing - cannot enforce C1)")

    return "\n".join(lines)


def _ollama_chat(
    host: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int = REQUEST_TIMEOUT_S,
    num_ctx: int = 4096,
) -> str:
    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
            "num_ctx": num_ctx,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {url}. Is it running? Original error: {e}"
        ) from e
    result = json.loads(raw)
    return result["message"]["content"]


def _safe_parse_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text[: -len("```")]
        text = text.strip()
        if text.startswith("json"):
            text = text[len("json"):].lstrip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start: end + 1])
        except json.JSONDecodeError:
            return None
    return None


def pick_k_local(
    varname: str,
    out_fcm_root: Path,
    centres_min: int,
    centres_max: int,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    tolerance_pct: float = 1.5,
    min_cluster_size: int = 3,
) -> KProposal:
    data_text = _format_varname_data(
        varname=varname,
        out_fcm_root=Path(out_fcm_root),
        centres_min=centres_min,
        centres_max=centres_max,
        tolerance_pct=tolerance_pct,
        min_cluster_size=min_cluster_size,
    )
    user_message = (
        f"{data_text}\n\n"
        f"Pick k for varname {varname} per the criteria. Respond as JSON only."
    )
    content = _ollama_chat(
        host=host,
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    parsed = _safe_parse_json(content)
    if parsed is None:
        raise RuntimeError(
            f"Local LLM for {varname} returned non-JSON:\n{content[:500]}"
        )
    try:
        k = int(parsed["k"])
        confidence = str(parsed["confidence"]).lower()
        reasoning = str(parsed["reasoning"]).strip()
    except (KeyError, TypeError, ValueError) as e:
        raise RuntimeError(
            f"Local LLM response for {varname} missing keys ({e}). Got: {parsed!r}"
        ) from e
    if not (centres_min <= k <= centres_max):
        raise RuntimeError(
            f"Local LLM proposed k={k} for {varname}, outside [{centres_min}, {centres_max}]."
        )
    return KProposal(varname=varname, k=k, confidence=confidence, reasoning=reasoning)


def propose_k_for_varnames_local(
    varnames: list[str],
    out_fcm_root: Path,
    centres_min: int,
    centres_max: int,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    tolerance_pct: float = 1.5,
    min_cluster_size: int = 3,
) -> list[KProposal]:
    """Drop-in replacement for the numeric and cloud agent pickers."""
    out_fcm_root = Path(out_fcm_root).resolve()
    if not out_fcm_root.is_dir():
        raise FileNotFoundError(f"out_fcm_root does not exist: {out_fcm_root}")

    proposals: list[KProposal] = []
    total = len(varnames)
    t_overall = time.time()

    for i, v in enumerate(varnames, 1):
        t0 = time.time()
        print(f"  [{i}/{total}] {v}: querying local LLM ({model})...",
              flush=True)
        p = pick_k_local(
            varname=v,
            out_fcm_root=out_fcm_root,
            centres_min=centres_min,
            centres_max=centres_max,
            model=model,
            host=host,
            tolerance_pct=tolerance_pct,
            min_cluster_size=min_cluster_size,
        )
        elapsed = time.time() - t0
        avg = (time.time() - t_overall) / i
        eta = avg * (total - i)
        print(f"  [{i}/{total}] {v}: k={p.k} ({p.confidence})  "
              f"[{elapsed:.1f}s, avg {avg:.1f}s, ETA {eta:.0f}s]",
              flush=True)
        proposals.append(p)
    return proposals


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Local-LLM (Ollama) k-picker. No cloud, no API key.",
    )
    parser.add_argument("--varnames", nargs="+", required=True)
    parser.add_argument("--out-root", default="./data/out_fcm")
    parser.add_argument("--centres-min", type=int, default=4)
    parser.add_argument("--centres-max", type=int, default=20)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--tolerance-pct", type=float, default=1.5)
    parser.add_argument("--min-cluster-size", type=int, default=3)
    args = parser.parse_args()

    proposals = propose_k_for_varnames_local(
        varnames=args.varnames,
        out_fcm_root=Path(args.out_root),
        centres_min=args.centres_min,
        centres_max=args.centres_max,
        model=args.model,
        host=args.host,
        tolerance_pct=args.tolerance_pct,
        min_cluster_size=args.min_cluster_size,
    )

    print(f"\n{'varname':<12} {'k':>3}  {'conf':<7}  reasoning")
    print("-" * 78)
    for p in proposals:
        print(f"{p.varname:<12} {p.k:>3}  {p.confidence:<7}  {p.reasoning}")


if __name__ == "__main__":
    _main()
