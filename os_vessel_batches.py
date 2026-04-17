"""Retry script for vessels that failed during the initial OpenSanctions batch matching run.

Loads failed IMOs from a previous output file, re-runs batch matching with a slower
rate limit, then deduplicates the results file to remove superseded error records.
"""

from py.open_sanctions.downloaders import VesselBatchMatcher

matcher = VesselBatchMatcher(output_file="data/open_sanctions_vessel_matches.jsonl")

# Load failed vessels from previous run
failed_imos = matcher.load_failed_vessels("data/open_sanctions_vessel_matches.jsonl")

print(f"\n⚠️  About to retry {len(failed_imos)} failed vessels")
print(f"Estimated API calls: ~{len(failed_imos) // 50 + 1}")
input("Press Enter to continue or Ctrl+C to cancel...")

# Retry with slower rate limiting
results = matcher.batch_match_vessels(
    failed_imos, 
    batch_size=50,
    rate_limit_delay=2.0
)

# Deduplicate to remove old errors that now succeeded
matcher.deduplicate_results("data/open_sanctions_vessel_matches.jsonl")

print(f"\n✅ Retry complete and deduplicated!")