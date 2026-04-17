"""Fetch full entity records for shadow fleet vessels from the OpenSanctions API.

Filters vessel matches by the 'mare.shadow' topic, then retrieves complete entity
data (ownership, flag history, tonnage, etc.) for each vessel.
"""

from py.open_sanctions.downloaders import VesselEntityFetcher

if __name__ == "__main__":
    fetcher = VesselEntityFetcher(output_file="data/shadow_fleet_full_entities.jsonl")
    
    # Load shadow fleet vessels
    vessels = fetcher.load_vessels_by_criteria(
        input_file="data/open_sanctions_vessel_matches.jsonl",
        topic_filter="mare.shadow"
    )
    
    print(f"\n⚠️  About to fetch full entity data for {len(vessels)} shadow fleet vessels")
    print(f"Estimated API calls: {len(vessels)}")
    print(f"Estimated time (at 2s per vessel): ~{len(vessels) * 2 / 60:.1f} minutes")
    input("Press Enter to continue or Ctrl+C to cancel...")
    
    # Fetch full entities
    results = fetcher.fetch_all_entities(vessels, rate_limit_delay=2.0)
    
    print(f"\n✅ Entity fetch complete!")
    print(f"API calls used: {results['total_api_calls']}")