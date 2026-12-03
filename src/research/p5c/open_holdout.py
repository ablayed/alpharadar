"""The ONLY supported way to open the protected holdout: ``python -m src.research.p5c.open_holdout``.

``--dry-run`` runs every pre-claim technical check that needs no authorisation record and writes
nothing (no token, no authorisation record, no claim, no protected access).

A real run authorises and opens in one process: it prints the frozen hashes, the window, the two
hypotheses and the accepted-risk text, asks for the exact confirmation phrase through ``input()``
(a typed local acknowledgement, not a cryptographic identity check), repeats all pre-claim checks,
generates a 256-bit token in memory (never printed, logged, stored or passed on argv/environment),
appends the single authorisation record bound to this run's nonce and PID, and opens through the
guard. It accepts no option other than ``--dry-run``.

Exit codes: 0 complete | 2 PRE_CLAIM refusal (nothing durable) | 3 authorisation write failed |
4 AUTHORISED_NO_CLAIM | 5 claim consumed before any read | 6 POST_CLAIM incomplete/deficient | 130 interrupt.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from . import constants as K
from . import guard as G
from . import runner as R
from .context import Context
from .opening import PRODUCTION_CONTEXT

REPO_ROOT = Path(__file__).resolve().parents[3]
EXIT_OK, EXIT_PRE, EXIT_AUTH_WRITE, EXIT_AUTH_NO_CLAIM, EXIT_CLAIM_FAILED, EXIT_POST, EXIT_INTERRUPT = (
    0, 2, 3, 4, 5, 6, 130)
NOT_EXECUTED = ("authorisation-record validation (needs the record written by the real run)",
                "post-claim gates: locked-label identity, bar identity, bar coverage, value_gate, tail_gate")


def _say(out: TextIO, text: str = "") -> None:
    out.write(text + "\n")
    out.flush()


def _print_checks(out: TextIO, checks: list[dict[str, Any]]) -> None:
    for c in checks:
        _say(out, f"  [{c['status']}] {c['name']}: {c['detail']}")


def _banner(out: TextIO, ctx: Context, info: dict[str, Any], amendment: dict[str, Any]) -> None:
    spec = info["spec"]
    _say(out, "=" * 78)
    _say(out, "AlphaRadar P5C-2: ONE-TIME OPENING OF THE PROTECTED HOLDOUT")
    _say(out, f"  manifest sha256 : {info['manifest_sha256']}")
    _say(out, f"  spec sha256     : {info['spec_sha256']}")
    _say(out, f"  window          : {spec['windows']['holdout']['start']} .. {spec['windows']['holdout']['end']} (decision days)")
    for key in ("H_A", "H_B"):
        h = spec["hypotheses"][key]
        _say(out, f"  {key}: {h['candidate']} vs {h['comparator']}, one-sided alpha {h['alpha_one_sided']}; {h['statistic']}")
    _say(out, "ACCEPTED RISKS (recorded in the authorisation record):")
    _say(out, amendment["accepted_risk_text"])
    _say(out, "The confirmation phrase is a local human acknowledgement, not a cryptographic identity check.")
    _say(out, "A durable claim prevents every automatic reopening; any failure after the claim is final.")
    _say(out, "=" * 78)


def _refuse(out: TextIO, exc: G.OpeningError) -> int:
    _say(out, f"{exc.classification}: {exc}")
    if exc.classification == "PRE_CLAIM":
        _say(out, "Nothing durable was created for this attempt.")
    return EXIT_PRE


def _authorise_and_claim(ctx: Context, info: dict[str, Any], risk_text: str,
                         out: TextIO) -> tuple[G.OpeningClaim | None, int]:
    """Create the token, append the single authorisation record, open. The token lives only here."""
    token, nonce, window = secrets.token_hex(32), secrets.token_hex(16), info["spec"]["windows"]["holdout"]
    try:
        G.append_authorisation(ctx, token=token, run_nonce=nonce, now=K.utc_now(),
                               manifest_sha256=info["manifest_sha256"], spec_sha256=info["spec_sha256"],
                               window=window, risk_text=risk_text)
    except BaseException as exc:
        _say(out, f"AUTHORISATION_WRITE_FAILED ({type(exc).__name__}): the registry state is unknown. No claim "
                  "was created. Inspect the registry tail; do not run again until its state is understood.")
        return None, EXIT_INTERRUPT if isinstance(exc, KeyboardInterrupt) else EXIT_AUTH_WRITE
    try:
        return G.open_core(ctx, token, window, nonce), EXIT_OK
    except G.OpeningRefused as exc:
        _say(out, f"AUTHORISED_NO_CLAIM: a HOLDOUT_AUTHORISATION record exists but no claim was created ({exc}).")
        _say(out, "The single-record rule blocks a second authorisation; reopening needs a new approved freeze.")
        return None, EXIT_AUTH_NO_CLAIM
    except G.ClaimConsumed as exc:
        pseudo = G.OpeningClaim("unknown", info["manifest_sha256"], info["spec_sha256"], K.utc_now())
        outcome = R.record_failure(ctx, pseudo, "claim", exc, {})
        _say(out, f"CLAIM_CONSUMED_BEFORE_ANY_READ: {exc}  (deficiency record: {outcome.deficiency_record})")
        return None, EXIT_CLAIM_FAILED
    except KeyboardInterrupt:
        _say(out, "INTERRUPTED during the claim: inspect artifacts/p5c/holdout_opening_claim.json and the "
                  "registry; never retried.")
        return None, EXIT_INTERRUPT


def execute(ctx: Context, *, dry_run: bool, input_fn: Callable[[str], str], out: TextIO) -> int:
    if ctx.enforce_repo_cwd and Path.cwd().resolve() != REPO_ROOT:
        _say(out, f"PRE_CLAIM: run this command from the repository root ({REPO_ROOT}).")
        return EXIT_PRE
    try:
        info = G.preclaim_checks(ctx, expected_auth_records=0, readiness_fatal=False)
    except G.OpeningError as exc:
        _say(out, "PRECLAIM_TECHNICAL_CHECKS_FAILED" if dry_run else "PRE_CLAIM REFUSED")
        return _refuse(out, exc)
    if dry_run:
        _say(out, f"manifest {info['manifest_sha256']}  spec {info['spec_sha256']}")
        _say(out, "  [PASS] authoritative manifest, all dependency hashes, environment, no earlier opening/claim/authorisation")
        _print_checks(out, info["checks"])
        for item in NOT_EXECUTED:
            _say(out, f"  [NOT_EXECUTED] {item}")
        ok = not info["failed_checks"]
        _say(out, "PRECLAIM_TECHNICAL_CHECKS_PASS (this does not mean the protected data are complete)" if ok
             else "PRECLAIM_TECHNICAL_CHECKS_FAILED: " + ", ".join(info["failed_checks"]))
        return EXIT_OK if ok else EXIT_PRE
    if info["failed_checks"]:
        _print_checks(out, [c for c in info["checks"] if c["status"] != "PASS"])
        _say(out, "PRE_CLAIM REFUSED: readiness failed: " + ", ".join(info["failed_checks"]))
        return EXIT_PRE
    amendment = json.loads((ctx.root / ctx.amendment_path).read_text("utf-8"))
    _banner(out, ctx, info, amendment)
    try:
        answer = input_fn(f"Type exactly  {K.CONFIRMATION_PHRASE}  to authorise: ")
    except (KeyboardInterrupt, EOFError):
        _say(out, "PRE_CLAIM: interrupted before authorisation; nothing was written.")
        return EXIT_PRE
    if answer != K.CONFIRMATION_PHRASE:
        _say(out, "PRE_CLAIM: the confirmation phrase did not match; nothing was written.")
        return EXIT_PRE
    try:                                                              # never rely on the earlier check
        info = G.preclaim_checks(ctx, expected_auth_records=0, readiness_fatal=True)
    except G.OpeningError as exc:
        return _refuse(out, exc)
    claim, code = _authorise_and_claim(ctx, info, amendment["accepted_risk_text"], out)
    if claim is None:
        return code
    _say(out, f"CLAIMED {claim.claim_id}: evaluating (gates, H_A, H_B); results are written as they complete.")
    outcome = R.run_and_record(ctx, claim)
    _say(out, f"STATE: {outcome.state} (stage {outcome.stage})")
    for name, digest in sorted(outcome.outputs.items()):
        _say(out, f"  {name}  sha256 {digest}")
    if outcome.state == R.COMPLETE:
        _say(out, "Results are recorded; read them from artifacts/p5c/holdout/. This command is never run again.")
        return EXIT_OK
    _say(out, f"{outcome.detail}")
    _say(out, f"Deficiency record: {outcome.deficiency_record}. No retry; the claim remains.")
    return EXIT_INTERRUPT if outcome.interrupted else EXIT_POST


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.research.p5c.open_holdout", add_help=True,
                                     description="One-time opening of the protected holdout (user-run only).")
    parser.add_argument("--dry-run", action="store_true",
                        help="run the pre-claim technical checks only; writes nothing")
    args = parser.parse_args(argv)
    return execute(PRODUCTION_CONTEXT, dry_run=bool(args.dry_run), input_fn=input, out=sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
