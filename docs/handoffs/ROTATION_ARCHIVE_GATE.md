# Rotation | offline prospective archive gate

This follow-up adds the local archive adapter to the already frozen
[matched-control protocol](ROTATION_PROSPECTIVE_MATCHED_CONTROLS.md).
There is no threshold, window, strategy, order, or deployment change.

From the repo root, on or after **August 1, 2027 at 00:00 UTC**:

    python -m scripts.research.rotation_archive_gate --cache /path/to/cache --output /existing/parent/new-report.json

Before that time it exits 2 without touching either path; there is no clock argument or
environment override. The cache must already contain the 20 official Binance spot hourly
zip archives plus their corresponding .CHECKSUM files, with the exact form
`{symbol}USDT-1h-{YYYY-MM}.zip` for TAO, PENDLE, SOL, AAVE and March through July 2027.
Obtain both files directly from the official archive source. The adapter has **no network
or download path**, does not enumerate the cache, and rejects mismatched or malformed
sidecars, invalid sizes/nonregular files, SHA-256 mismatch, archive/schema errors,
and missing/duplicate/mistimed rows. It verifies the whole July archive for provenance,
but only July 1 00:00 UTC is retained for liquidation. March rows supply covariates only,
and no trade, outcome, or metric for March is produced.

On success the adapter writes one non-overwriting JSON with the exact file manifest and
observed SHA-256s, market comparison and all paper-review checks. It never creates parent
directories. Missing/inconsistent data or an existing output exits 2. If interrupted during
the file write, keep the existing partial report for inspection and choose a new output
name. This checks local integrity, not independent bulletin authenticity: the downloaded
sidecars must be trusted inputs and cannot yet be frozen by digest because the months
are still future. A positive result is only a reason to consider further paper review.

Tested with synthetic whole-month zip fixtures and a real pre-readiness CLI invocation.
No authentic market archives, held-out outcomes, pilot or Azure resources were accessed.
