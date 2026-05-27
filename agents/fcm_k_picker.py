"""
fcm_k_picker.py - agent that picks the FCM cluster count `k` for each
target variable by looking at the elbow plot AND boxplots, applying the
project's expert criteria.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    tool,
)


@dataclass
class KProposal:
    varname: str
    k: int
    confidence: str
    reasoning: str


SYSTEM_PROMPT = """\
You are reproducing the expert decision process for picking the Fuzzy
C-Means (FCM) cluster count `k` for each target variable in a downstream
LDA + z-scores pipeline. This is NOT a simple "find the elbow" task.

For each varname V you have access to:
  - <root>/V/V_fcm_elbow.png      line plot, mean & median max-membership vs k
  - <root>/V/V_dfMeanMemb.csv     same numbers as a table
  - <root>/V/V_fcm_class_<k>.png  boxplot per k; clusters on x-axis ordered
                                    by median target value

EXPERT CRITERIA (priority order):

(C1) NO DEGENERATE CLUSTERS - HARD CONSTRAINT.
     A "box" collapsed to a single line means a 1-2-observation cluster,
     which breaks downstream LDA. NEVER propose a k with a degenerate
     cluster, regardless of membership.

(C2) DEFAULT TO best_memb's K. WALK HIGHER ONLY ON EVIDENCE.
     best_memb = max(mean_membership over k=5..centres_max where C1 passes).
     in_band = (best_memb - this_memb) / best_memb * 100 <= 2.5

     DEFAULT pick = the k where best_memb occurs. This is usually low
     (k=5 or k=6). Do NOT walk higher just because a higher k is in-band.

     WALK to a higher k k' only if at least one of:
       (a) UPTICK: k' is a clear local maximum (this_memb > previous_memb),
           AND in-band, AND boxplots clean. Distinguish from noise
           fluctuations in a flat tail (e.g. < 0.005 absolute change in a
           plateau region is noise, not a meaningful uptick).
       (b) SUSTAINED PLATEAU: the membership stays in-band across many
           consecutive k values (e.g. all k from best_memb up to
           centres_max are within 2.5%). In that case walk to the highest
           clean k.

     Worked example (BPH, DEFAULT case):
       k=5: 0.846, k=6: 0.847 (best), k=7: 0.840, k=8: 0.835, k=9: 0.823.
       Monotonic decline after k=6. No upticks. Not a plateau (k=9 already
       out at 2.83%). -> stay at best_memb's k=6.

     Worked example (HL, PLATEAU case):
       Range k=5..20 stays within ~1.7% of best_memb -> sustained plateau.
       -> walk to highest clean k=20.

     Worked example (SPH, UPTICK case):
       best_memb at k=5. k=6 lower; k=7 (0.848) > k=6 (0.846) clear uptick,
       in-band, clean. -> walk to k=7.

(C3) MEMBERSHIP IDENTIFIES CANDIDATES, NOT THE WINNER.
     Look for upticks, plateaus, shoulders. Median is volatile;
     tiebreaker only.

(C4) IGNORE k=4 BY DEFAULT. Only propose k=4 if everything else is
     degenerate.

(C5) THE 2.5% TOLERANCE IS A SOFT DEFAULT.
     (a) Local uptick at higher k is in-band regardless of drop.
     (b) Near threshold (2.6-3.0% drop) with unusually clean boxplots
         may be included; note in reasoning.

WORKED EXAMPLES:
  MTHTLD: k=20,13,12 degenerate; k=11 clean; k=10 clean with higher
          membership -> PICK k=10.
  S2DBH:  smooth decline, uptick at k=7 vs k=6, all clean -> k=7.
  SPH:    same uptick pattern -> k=7.

PROCESS:
  Step 1. Read V_fcm_elbow.png and V_dfMeanMemb.csv.
  Step 2. Compute best_memb. Build candidate set: in-band k per C2,
          plus upticks per C5(a). Exclude k=4 (C4).
  Step 3. Read V_fcm_class_<k>.png for each candidate. Apply C1 to
          eliminate degenerate k. Expect 2-4 boxplot reads.
  Step 4. Pick per C2: DEFAULT to best_memb's k. Walk higher only on
          uptick (C5a) or sustained plateau evidence. Do not walk higher
          just because a higher k is in-band.
  Step 5. Confidence: high (clear), medium (2+ defensible), low (many
          eliminated).
  Step 6. One-sentence reasoning: candidate set, rejections, final
          pick justification.

When done with EVERY varname, call submit_proposals exactly once.

Required call shape (exact key names, case-sensitive):
    submit_proposals(proposals=[
      {"varname": "BPH", "k": 6, "confidence": "high",
       "reasoning": "best_memb=0.847 at k=6; monotonic decline after; "
                    "no uptick; not plateau (k=9 out); stay at k=6."},
      ...
    ])
Required keys: varname (str), k (int), confidence (str), reasoning
(str). Spelling: "reasoning", not "reason" or "rationale".

Hard rules:
  - k in [centres_min, centres_max].
  - One proposal per varname; do not skip.
  - After submitting, stop. Do not say anything else.
"""


def _make_submit_tool(capture: dict[str, Any]):
    @tool(
        "submit_proposals",
        "Submit final k proposals for every varname. Call exactly once.",
        {"proposals": list},
    )
    async def submit_proposals(args: dict[str, Any]) -> dict[str, Any]:
        proposals = args.get("proposals", [])
        if not isinstance(proposals, list) or not proposals:
            return {
                "content": [{"type": "text", "text": "ERROR: proposals must be a non-empty list."}],
                "is_error": True,
            }
        ALIASES = ("reasoning", "reason", "rationale", "explanation")
        normalized: list[dict[str, Any]] = []
        for p in proposals:
            if not isinstance(p, dict):
                return {
                    "content": [{"type": "text", "text": f"ERROR: each proposal must be an object: {p!r}"}],
                    "is_error": True,
                }
            reasoning_val = None
            for alias in ALIASES:
                if alias in p:
                    reasoning_val = p[alias]
                    break
            entry = {
                "varname": p.get("varname"),
                "k": p.get("k"),
                "confidence": p.get("confidence"),
                "reasoning": reasoning_val,
            }
            missing = [k for k, v in entry.items() if v is None]
            if missing:
                return {
                    "content": [{"type": "text", "text": f"ERROR: missing keys {missing} in {p.get('varname', '?')}. Resubmit all."}],
                    "is_error": True,
                }
            normalized.append(entry)
        capture["proposals"] = normalized
        return {"content": [{"type": "text", "text": f"Recorded {len(normalized)} proposals. You may stop."}]}

    return submit_proposals


def _truncate(s: str, n: int = 280) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def _log_message(msg: Any) -> None:
    if isinstance(msg, SystemMessage):
        data = getattr(msg, "data", None)
        if data and getattr(msg, "subtype", "") == "init":
            print(f"  [system/init] model={data.get('model')}  tools={len(data.get('tools', []))}  mcp_servers={data.get('mcp_servers')}")
        else:
            print(f"  [system/{getattr(msg, 'subtype', '?')}]")
        return
    if isinstance(msg, AssistantMessage):
        for block in msg.content:
            if isinstance(block, TextBlock):
                print(f"  [assistant.text] {_truncate(block.text)}")
            elif isinstance(block, ToolUseBlock):
                print(f"  [assistant.tool_use] name={block.name}  input={_truncate(str(block.input))}")
            else:
                print(f"  [assistant.{type(block).__name__}]")
        return
    if isinstance(msg, UserMessage):
        content = msg.content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, ToolResultBlock):
                    body = block.content
                    if isinstance(body, list):
                        body = " | ".join(getattr(b, "text", str(b)) for b in body)
                    err = " ERROR" if getattr(block, "is_error", False) else ""
                    print(f"  [tool_result{err}] {_truncate(str(body))}")
                else:
                    print(f"  [user.{type(block).__name__}]")
        else:
            print(f"  [user] {_truncate(str(content))}")
        return
    if isinstance(msg, ResultMessage):
        print(f"  [result] subtype={getattr(msg, 'subtype', '?')}  turns={getattr(msg, 'num_turns', '?')}  cost_usd={getattr(msg, 'total_cost_usd', '?')}  is_error={getattr(msg, 'is_error', '?')}")
        if getattr(msg, "is_error", False):
            print(f"  [result.error] result={getattr(msg, 'result', None)}")
        return
    print(f"  [{type(msg).__name__}] {_truncate(str(msg))}")


async def propose_k_for_varnames(
    varnames: list[str],
    out_fcm_root: Path,
    centres_min: int,
    centres_max: int,
    model: str | None = None,
    verbose: bool = False,
) -> list[KProposal]:
    out_fcm_root = Path(out_fcm_root).resolve()
    if not out_fcm_root.is_dir():
        raise FileNotFoundError(f"out_fcm_root does not exist: {out_fcm_root}")

    file_lines = []
    for v in varnames:
        elbow = out_fcm_root / v / f"{v}_fcm_elbow.png"
        memb = out_fcm_root / v / f"{v}_dfMeanMemb.csv"
        box_dir = out_fcm_root / v
        file_lines.append(f"  - {v}\n      elbow:     {elbow}\n      table:     {memb}\n      boxplots:  {box_dir}/{v}_fcm_class_<k>.png  (read 2-4 for top candidates)")
    user_message = (
        f"Pick k for each of these {len(varnames)} variables. "
        f"Swept range k in [{centres_min}, {centres_max}]. Follow the "
        f"system prompt exactly.\n\nPer-variable inputs:\n"
        + "\n".join(file_lines)
        + f"\n\nWhen done with all {len(varnames)}, call submit_proposals once."
    )

    capture: dict[str, Any] = {}
    submit_tool = _make_submit_tool(capture)
    server = create_sdk_mcp_server(name="k_picker", version="1.0.0", tools=[submit_tool])

    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        allowed_tools=["Read", "mcp__k_picker__submit_proposals"],
        mcp_servers={"k_picker": server},
        max_turns=200,
        permission_mode="bypassPermissions",
        cwd=str(out_fcm_root.parent.parent),
    )
    if model:
        options.model = model

    final_error: str | None = None

    async with ClaudeSDKClient(options=options) as client:
        await client.query(user_message)
        async for msg in client.receive_response():
            if verbose:
                _log_message(msg)
            if isinstance(msg, ResultMessage) and getattr(msg, "is_error", False):
                final_error = str(getattr(msg, "result", "unknown error"))

    if final_error is not None:
        raise RuntimeError(
            f"Agent loop ended with an upstream error: {final_error!r}.\n"
            f"This is NOT a bug in the k-picker - it's the Claude SDK/API\n"
            f"rejecting the request before any work could start.\n"
            f"Common causes:\n"
            f"  - ANTHROPIC_API_KEY unset or invalid\n"
            f"  - authenticated account/org has a $0 spending limit\n"
            f"  - 5-hour rate limit exhausted on free-tier account\n"
            f"Fix the auth/billing condition, then rerun."
        )

    if "proposals" not in capture:
        raise RuntimeError(
            "Agent finished without calling submit_proposals AND without\n"
            "reporting an upstream error. Rerun with --verbose to inspect\n"
            "the message stream."
        )

    proposals_raw = capture["proposals"]
    by_varname = {p["varname"]: p for p in proposals_raw}
    missing = [v for v in varnames if v not in by_varname]
    if missing:
        raise RuntimeError(f"Agent did not submit proposals for: {missing}")

    out: list[KProposal] = []
    for v in varnames:
        p = by_varname[v]
        k = int(p["k"])
        if not (centres_min <= k <= centres_max):
            raise RuntimeError(f"Agent proposed k={k} for {v}, outside [{centres_min}, {centres_max}].")
        out.append(KProposal(
            varname=v,
            k=k,
            confidence=str(p["confidence"]).lower(),
            reasoning=str(p["reasoning"]).strip(),
        ))
    return out


def _main() -> None:
    import argparse
    import asyncio

    parser = argparse.ArgumentParser()
    parser.add_argument("--varnames", nargs="+", required=True)
    parser.add_argument("--out-root", default="./data/out_fcm")
    parser.add_argument("--centres-min", type=int, default=4)
    parser.add_argument("--centres-max", type=int, default=20)
    parser.add_argument("--model", default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    proposals = asyncio.run(propose_k_for_varnames(
        varnames=args.varnames,
        out_fcm_root=Path(args.out_root),
        centres_min=args.centres_min,
        centres_max=args.centres_max,
        model=args.model,
        verbose=args.verbose,
    ))

    print(f"\n{'varname':<12} {'k':>3}  {'conf':<7}  reasoning")
    print("-" * 78)
    for p in proposals:
        print(f"{p.varname:<12} {p.k:>3}  {p.confidence:<7}  {p.reasoning}")


if __name__ == "__main__":
    _main()
