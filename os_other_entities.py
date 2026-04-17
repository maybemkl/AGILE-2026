"""Fetch full entity records for non-vessel entities (owners, operators, managers, etc.).

Loads unique entities from the vessel-entity relationship CSV and fetches their full
OpenSanctions data using either batched /match or individual /entities endpoints.
"""

from py.open_sanctions.downloaders import EntityFetcher

if __name__ == "__main__":
    fetcher = EntityFetcher(output_file="data/entity_full_data.jsonl")

    # Load unique entities from CSV
    entities_df = fetcher.load_unique_entities("data/all_vessel_entities.csv")

    # Default: use match endpoint (batched, more efficient)
    use_match = True
    batch_size = 50

    estimated_calls = (len(entities_df) // batch_size + 1) if use_match else len(entities_df)

    print(f"\n⚠️  About to fetch full data for {len(entities_df)} unique entities")
    print(f"Method: {'Batched (/match/default)' if use_match else 'Individual (/entities)'}")
    print(f"Estimated API calls: {estimated_calls}")
    print(f"Estimated time: ~{estimated_calls * 2 / 60:.1f} minutes")
    input("Press Enter to continue or Ctrl+C to cancel...")

    # Fetch all entities
    results = fetcher.fetch_all_entities(
        entities_df, 
        rate_limit_delay=2.0, 
        resume=True,
        use_match_endpoint=True,  # Default: batched
        batch_size=50
    )

    print(f"\n✅ Entity fetch complete!")
    print(f"API calls used: {results['total_api_calls']}")