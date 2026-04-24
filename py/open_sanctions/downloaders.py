"""OpenSanctions API downloaders for vessel matching and entity fetching."""

from datetime import datetime
from pathlib import Path
from typing import List, Dict, Set

import json
import os
import pandas as pd
import requests
import time
import urllib.request

from dotenv import load_dotenv

load_dotenv()

OS_API_KEY = os.getenv("OS_API_KEY_MCGILL")
headers = {"Authorization": OS_API_KEY}

def dl_maritime_csv(out_dir: str | Path) -> Path:
    URL = "https://data.opensanctions.org/datasets/20260209/maritime/maritime.csv"
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / "maritime.csv"

    # download to a temp file first (avoids partial files on failure)
    tmp_file = out_file.with_suffix(".csv.tmp")

    urllib.request.urlretrieve(URL, tmp_file)

    # atomic replace
    tmp_file.replace(out_file)

    return out_file

class VesselBatchMatcher:
    """Batch-match vessels against the OpenSanctions maritime dataset by IMO number.

    Results are written incrementally to a JSONL file so that partial runs can be
    resumed. Includes retry logic and rate-limit handling.
    """

    def __init__(self, output_file="data/vessel_matches.jsonl"):
        self.headers = headers
        self.output_file = output_file
        self.api_calls = 0
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
    def load_failed_vessels(self, input_file):
        """
        Load vessels that had API errors from previous run
        
        Args:
            input_file: JSONL file with previous results
            
        Returns:
            List of IMO numbers that failed
        """
        failed_imos = []
        
        print(f"Loading failed vessels from: {input_file}")
        
        with open(input_file, 'r') as f:
            for line in f:
                record = json.loads(line)
                
                # Check if this vessel had an API error
                if record.get('error') and 'API error' in record.get('error', ''):
                    failed_imos.append(record['imo'])
        
        print(f"Found {len(failed_imos)} vessels with API errors to retry")
        return failed_imos
    
    def batch_match_vessels(self, imo_numbers: List[str], batch_size=50, rate_limit_delay=2.0):
        """
        Match vessels in batches and save to JSONL
        
        Args:
            imo_numbers: List of IMO numbers (e.g., ["IMO9247883", "IMO1234567", ...])
            batch_size: Number of queries per API call (max 50)
            rate_limit_delay: Seconds to wait between batches (increased to 2.0)
        """
        total_vessels = len(imo_numbers)
        total_batches = (total_vessels + batch_size - 1) // batch_size
        
        print(f"\nStarting batch matching for {total_vessels} vessels")
        print(f"Batches: {total_batches} (batch size: {batch_size})")
        print(f"Rate limit delay: {rate_limit_delay}s between batches")
        print(f"Output file: {self.output_file}")
        print("=" * 60)
        
        successful = 0
        no_match = 0
        failed = 0
        
        # Open file in append mode
        with open(self.output_file, 'a') as f:
            for batch_num in range(total_batches):
                start_idx = batch_num * batch_size
                end_idx = min(start_idx + batch_size, total_vessels)
                batch = imo_numbers[start_idx:end_idx]
                
                print(f"\n[Batch {batch_num + 1}/{total_batches}] Processing vessels {start_idx + 1}-{end_idx}")
                
                # Build query with all vessels in this batch
                queries = {}
                for idx, imo in enumerate(batch):
                    query_id = f"q{start_idx + idx}"
                    queries[query_id] = {
                        "schema": "Vessel",
                        "properties": {"imoNumber": [imo]}
                    }
                
                # Make batch API call with retry logic
                max_retries = 3
                success = False
                
                for attempt in range(max_retries):
                    try:
                        response = requests.post(
                            "https://api.opensanctions.org/match/maritime",
                            headers=self.headers,
                            json={"queries": queries},
                            timeout=60
                        )
                        self.api_calls += 1
                        
                        # Check for rate limiting
                        if response.status_code == 429:
                            retry_after = int(response.headers.get('Retry-After', 60))
                            print(f"  ⏸️  Rate limited. Waiting {retry_after} seconds... (attempt {attempt + 1}/{max_retries})")
                            time.sleep(retry_after)
                            continue
                        
                        response.raise_for_status()
                        results = response.json()
                        success = True
                        
                        # Process each vessel in the batch
                        for idx, imo in enumerate(batch):
                            query_id = f"q{start_idx + idx}"
                            vessel_results = results.get("responses", {}).get(query_id, {}).get("results", [])
                            
                            if vessel_results:
                                # Take the top match
                                match = vessel_results[0]
                                
                                # Create record - save everything from the match
                                record = {
                                    "imo": imo,
                                    "entity_id": match.get("id"),
                                    "name": match.get("caption"),
                                    "score": match.get("score"),
                                    "schema": match.get("schema"),
                                    "properties": match.get("properties", {}),
                                    "datasets": match.get("datasets", []),
                                    "referents": match.get("referents", []),
                                    "target": match.get("target"),
                                    "first_seen": match.get("first_seen"),
                                    "last_seen": match.get("last_seen"),
                                    "last_change": match.get("last_change"),
                                    "fetched_at": datetime.now().isoformat()
                                }
                                
                                # Write to JSONL
                                f.write(json.dumps(record) + '\n')
                                f.flush()
                                
                                # Check for shadow fleet topic
                                topics = match.get("properties", {}).get("topics", [])
                                shadow_flag = "🚢 SHADOW" if "mare.shadow" in topics else ""
                                
                                print(f"  ✓ {imo}: {match.get('caption')} {shadow_flag}")
                                successful += 1
                            else:
                                # No match found
                                record = {
                                    "imo": imo,
                                    "entity_id": None,
                                    "name": None,
                                    "error": "No match found",
                                    "fetched_at": datetime.now().isoformat()
                                }
                                f.write(json.dumps(record) + '\n')
                                f.flush()
                                print(f"  ✗ {imo}: No match found")
                                no_match += 1
                        
                        break  # Success, exit retry loop
                        
                    except requests.exceptions.RequestException as e:
                        if attempt < max_retries - 1:
                            wait_time = (attempt + 1) * 5
                            print(f"  ⚠️  Error: {str(e)}. Retrying in {wait_time}s...")
                            time.sleep(wait_time)
                        else:
                            print(f"  ✗ API Error after {max_retries} attempts: {str(e)}")
                            # Write error records for all vessels in failed batch
                            for imo in batch:
                                record = {
                                    "imo": imo,
                                    "entity_id": None,
                                    "error": f"API error: {str(e)}",
                                    "fetched_at": datetime.now().isoformat()
                                }
                                f.write(json.dumps(record) + '\n')
                                f.flush()
                                failed += 1
                
                print(f"  Batch complete. API calls: {self.api_calls} | Success: {successful} | No match: {no_match} | Failed: {failed}")
                
                # Rate limiting between batches (only if successful)
                if success and batch_num < total_batches - 1:
                    print(f"  Waiting {rate_limit_delay}s before next batch...")
                    time.sleep(rate_limit_delay)
        
        print("\n" + "=" * 60)
        print("BATCH MATCHING COMPLETE")
        print(f"Total API calls: {self.api_calls}")
        print(f"Successful: {successful}")
        print(f"No match: {no_match}")
        print(f"Failed: {failed}")
        print(f"Results appended to: {self.output_file}")
        
        return {
            'successful': successful,
            'no_match': no_match,
            'failed': failed,
            'total_api_calls': self.api_calls
        }

    def deduplicate_results(self, input_file):
        """
        Remove duplicate IMO entries, keeping only the latest result
        (This removes old error entries that were successfully retried)

        Args:
            input_file: JSONL file to deduplicate
        """
        print(f"\nDeduplicating results in: {input_file}")

        # Load all records, keeping only the latest for each IMO
        latest_records = {}

        with open(input_file, 'r') as f:
            for line in f:
                record = json.loads(line)
                imo = record.get('imo')

                if imo:
                    # Keep the latest record (overwrites previous)
                    latest_records[imo] = record

        # Write back deduplicated records
        temp_file = input_file + '.tmp'
        with open(temp_file, 'w') as f:
            for record in latest_records.values():
                f.write(json.dumps(record) + '\n')

        # Replace original file
        os.replace(temp_file, input_file)

        print(f"✓ Deduplicated to {len(latest_records)} unique vessels")

        # Count current status
        successful = sum(1 for r in latest_records.values() if r.get('entity_id'))
        errors = sum(1 for r in latest_records.values() if r.get('error'))

        print(f"  - Successful matches: {successful}")
        print(f"  - Still with errors: {errors}")
    
class VesselEntityFetcher:
    """Fetch full entity records for shadow-fleet vessels from the OpenSanctions API.

    Takes Phase 1 vessel match results (from VesselBatchMatcher) and retrieves the
    complete entity data for each vessel, writing results to a JSONL file.
    """

    def __init__(self, output_file="data/vessel_full_entities.jsonl"):
        self.headers = headers
        self.output_file = output_file
        self.api_calls = 0
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
    def load_vessels_by_criteria(self, input_file, topic_filter=None, dataset_filter=None):
        """
        Load vessels matching specific criteria from Phase 1 data
        
        Args:
            input_file: JSONL file with vessel match results
            topic_filter: Optional topic to filter by (e.g., "mare.shadow")
            dataset_filter: Optional dataset to filter by (e.g., "eu_sanctions_map")
        
        Returns:
            List of vessel records matching criteria
        """
        matching_vessels = []
        total = 0
        no_entity_id = 0
        filtered_out = 0
        
        print(f"Loading vessels from: {input_file}")
        if topic_filter:
            print(f"Filtering by topic: {topic_filter}")
        if dataset_filter:
            print(f"Filtering by dataset: {dataset_filter}")
        
        with open(input_file, 'r') as f:
            for line in f:
                total += 1
                record = json.loads(line)
                
                # Skip vessels with no entity_id
                if not record.get('entity_id'):
                    no_entity_id += 1
                    continue
                
                # Apply topic filter if specified
                if topic_filter:
                    topics = record.get("properties", {}).get("topics", [])
                    if topic_filter not in topics:
                        filtered_out += 1
                        continue
                
                # Apply dataset filter if specified
                if dataset_filter:
                    datasets = record.get("datasets", [])
                    if dataset_filter not in datasets:
                        filtered_out += 1
                        continue
                
                matching_vessels.append(record)
        
        print(f"\nFilter results:")
        print(f"  Total vessels in file: {total}")
        print(f"  No entity_id: {no_entity_id}")
        print(f"  Filtered out: {filtered_out}")
        print(f"  ✓ Vessels matching criteria: {len(matching_vessels)}")
        
        return matching_vessels
    
    def load_already_fetched(self, output_file: str) -> set[str]:
        """Load IMOs already successfully fetched to support resumable runs.

        Args:
            output_file: Path to the JSONL output file from a previous run.

        Returns:
            Set of IMO strings that have a 'full_entity' entry.
        """
        fetched_imos = set()

        if not os.path.exists(output_file):
            return fetched_imos

        with open(output_file, 'r') as f:
            for line in f:
                record = json.loads(line)
                if record.get('full_entity'):  # Only count successful fetches
                    fetched_imos.add(record.get('imo'))

        return fetched_imos

    
    def fetch_full_entity(self, entity_id: str, max_retries=3) -> Dict:
        """
        Fetch full entity data with retry logic for rate limits
        
        Args:
            entity_id: Entity ID from Phase 1
            max_retries: Maximum number of retries for rate limit errors
        
        Returns:
            Full entity data or None if failed
        """
        for attempt in range(max_retries):
            try:
                response = requests.get(
                    f"https://api.opensanctions.org/entities/{entity_id}",
                    headers=self.headers,
                    timeout=30
                )
                self.api_calls += 1
                
                # Check for rate limiting
                if response.status_code == 429:
                    retry_after = int(response.headers.get('Retry-After', 60))
                    print(f"  ⏸️  Rate limited. Waiting {retry_after} seconds... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_after)
                    continue
                
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5  # Exponential backoff: 5, 10, 15 seconds
                    print(f"  ⚠️  Error: {str(e)}. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"  ✗ API Error after {max_retries} attempts: {str(e)}")
                    return None
        
        return None
    
    def fetch_all_entities(self, vessels: List[Dict], rate_limit_delay: float = 2.0, resume: bool = False) -> dict:
        """Fetch full entity data for all vessels with rate limiting.

        Args:
            vessels: List of vessel records from Phase 1 (VesselBatchMatcher output).
            rate_limit_delay: Seconds to wait between requests.
            resume: If True, skip vessels already present in the output file.

        Returns:
            Dictionary with 'successful', 'failed', and 'total_api_calls' counts.
        """
        # Filter out already-fetched if resuming


        if resume:
            already_fetched = self.load_already_fetched(self.output_file)
            vessels = [v for v in vessels if v['imo'] not in already_fetched]
            print(f"✓ Skipping {len(already_fetched)} already-fetched vessels")
            print(f"✓ Remaining to fetch: {len(vessels)}")

        total = len(vessels)
        successful = 0
        failed = 0
        
        print(f"\nStarting entity fetch for {total} vessels")
        print(f"Output file: {self.output_file}")
        print(f"Rate limit delay: {rate_limit_delay}s between requests")
        print(f"Estimated API calls: {total}")
        print("=" * 60)
        
        start_time = time.time()
        file_mode = 'a' if resume else 'w'
        with open(self.output_file, file_mode) as f:
            for idx, vessel in enumerate(vessels, 1):
                entity_id = vessel['entity_id']
                imo = vessel['imo']
                name = vessel['name']
                
                print(f"\n[{idx}/{total}] {imo}: {name}")
                
                # Fetch full entity with retry logic
                entity_data = self.fetch_full_entity(entity_id, max_retries=3)
                
                if entity_data:
                    # Combine Phase 1 data with full entity
                    full_record = {
                        "imo": imo,
                        "phase1_data": vessel,
                        "full_entity": entity_data,
                        "fetched_at": datetime.now().isoformat()
                    }
                    
                    # Write to JSONL
                    f.write(json.dumps(full_record) + '\n')
                    f.flush()
                    
                    # Show ownership info if available
                    props = entity_data.get('properties', {})
                    if 'ownershipAsset' in props:
                        ownership_count = len(props['ownershipAsset'])
                        print(f"  ✓ Found {ownership_count} ownership record(s)")
                    else:
                        print(f"  ✓ Fetched (no ownership data)")
                    
                    successful += 1
                else:
                    # Save error record
                    error_record = {
                        "imo": imo,
                        "phase1_data": vessel,
                        "full_entity": None,
                        "error": "Failed to fetch entity",
                        "fetched_at": datetime.now().isoformat()
                    }
                    f.write(json.dumps(error_record) + '\n')
                    f.flush()
                    
                    failed += 1
                
                # Progress update
                elapsed = time.time() - start_time
                avg_time = elapsed / idx
                remaining = (total - idx) * avg_time
                
                print(f"  Progress: {idx}/{total} | API calls: {self.api_calls} | Success: {successful} | Failed: {failed}")
                print(f"  Elapsed: {elapsed/60:.1f}m | ETA: {remaining/60:.1f}m")
                
                # Rate limiting
                if idx < total:
                    time.sleep(rate_limit_delay)
        
        # Final summary
        elapsed = time.time() - start_time
        print("\n" + "=" * 60)
        print("ENTITY FETCH COMPLETE")
        print(f"Total vessels processed: {total}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total API calls: {self.api_calls}")
        print(f"Time elapsed: {elapsed/60:.1f} minutes")
        print(f"Results saved to: {self.output_file}")
        
        return {
            'successful': successful,
            'failed': failed,
            'total_api_calls': self.api_calls
        }

class EntityFetcher:
    """Fetch full entity records for non-vessel entities (owners, operators, etc.).

    Supports both batched matching via /match/maritime and individual lookups via
    /entities. Results are written incrementally to a JSONL file.
    """

    def __init__(self, output_file="data/entity_full_data.jsonl"):
        self.headers = headers
        self.output_file = output_file
        self.api_calls = 0
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
    def load_unique_entities(self, input_csv: str) -> pd.DataFrame:
        """
        Load unique entities from vessel entities CSV
        
        Args:
            input_csv: CSV file with vessel-entity relationships
            
        Returns:
            DataFrame with unique entities
        """
        print(f"Loading entities from: {input_csv}")
        
        df = pd.read_csv(input_csv)
        
        # Get unique entities
        unique_entities = df[['entity_id', 'entity_name', 'entity_schema', 'entity_country']].drop_duplicates('entity_id')
        
        print(f"\nTotal relationships: {len(df)}")
        print(f"Unique entities: {len(unique_entities)}")
        
        # Show breakdown by schema
        print(f"\nEntity types:")
        print(unique_entities['entity_schema'].value_counts())
        
        return unique_entities
    
    def load_already_fetched(self, output_file: str) -> set[str]:
        """Load entity IDs already successfully fetched to support resumable runs.

        Args:
            output_file: Path to the JSONL output file from a previous run.

        Returns:
            Set of entity ID strings that have an 'entity_data' entry.
        """
        fetched_ids = set()
        
        if not os.path.exists(output_file):
            return fetched_ids
        
        with open(output_file, 'r') as f:
            for line in f:
                record = json.loads(line)
                if record.get('entity_data'):  # Only count successful fetches
                    fetched_ids.add(record.get('entity_id'))
        
        return fetched_ids
    
    def batch_match_entities(self, entities_batch: List, batch_size=50):
        """
        Match entities in batches using /match/maritime endpoint

        Args:
            entities_batch: List of entity tuples (from DataFrame.itertuples())
            batch_size: Number of queries per API call (max 50)

        Returns:
            Dictionary mapping entity_id to match result
        """
        results = {}

        # Build batch query using NAME and SCHEMA
        queries = {}
        for idx, row in enumerate(entities_batch):
            queries[f"q{idx}"] = {
                "schema": row.entity_schema if row.entity_schema else "LegalEntity",
                "properties": {
                    "name": [row.entity_name]
                }
            }

        try:
            response = requests.post(
                "https://api.opensanctions.org/match/maritime",  # ← Changed from /match/default
                headers=self.headers,
                json={"queries": queries},
                timeout=60
            )
            self.api_calls += 1

            # Check for rate limiting
            if response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', 60))
                print(f"  ⏸️  Rate limited. Waiting {retry_after} seconds...")
                time.sleep(retry_after)
                # Retry once
                response = requests.post(
                    "https://api.opensanctions.org/match/maritime",  # ← Changed here too
                    headers=self.headers,
                    json={"queries": queries},
                    timeout=60
                )
                self.api_calls += 1

            response.raise_for_status()
            match_results = response.json()

            # Extract results
            for idx, row in enumerate(entities_batch):
                query_id = f"q{idx}"
                query_results = match_results.get("responses", {}).get(query_id, {}).get("results", [])

                if query_results:
                    # Take top match
                    results[row.entity_id] = query_results[0]
                else:
                    results[row.entity_id] = None

        except requests.exceptions.RequestException as e:
            print(f"  ✗ Batch API Error: {str(e)}")
            # Return None for all entities in failed batch
            for row in entities_batch:
                results[row.entity_id] = None

        return results
    
    def fetch_entity_direct(self, entity_id: str, max_retries=3) -> Dict:
        """
        Fetch full entity data using /entities endpoint (one at a time)
        
        Args:
            entity_id: Entity ID to fetch
            max_retries: Maximum number of retries for rate limit errors
        
        Returns:
            Full entity data or None if failed
        """
        for attempt in range(max_retries):
            try:
                response = requests.get(
                    f"https://api.opensanctions.org/entities/{entity_id}",
                    headers=self.headers,
                    timeout=30
                )
                self.api_calls += 1
                
                # Check for rate limiting
                if response.status_code == 429:
                    retry_after = int(response.headers.get('Retry-After', 60))
                    print(f"  ⏸️  Rate limited. Waiting {retry_after} seconds... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_after)
                    continue
                
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5
                    print(f"  ⚠️  Error: {str(e)}. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"  ✗ API Error after {max_retries} attempts: {str(e)}")
                    return None
        
        return None
    
    def fetch_all_entities(self, entities_df: pd.DataFrame, rate_limit_delay=2.0, resume=False, use_match_endpoint=True, batch_size=50):
        """
        Fetch full data for all unique entities

        Args:
            entities_df: DataFrame with unique entities
            rate_limit_delay: Seconds to wait between requests (for direct endpoint) or batches (for match endpoint)
            resume: If True, skip entities already in output file
            use_match_endpoint: If True, use /match/default (batched, default). If False, use /entities (one by one)
            batch_size: Number of entities per batch (only for match endpoint, max 50)
        """
        # Filter out already-fetched if resuming
        if resume:
            already_fetched = self.load_already_fetched(self.output_file)
            entities_df = entities_df[~entities_df['entity_id'].isin(already_fetched)]
            print(f"✓ Skipping {len(already_fetched)} already-fetched entities")
            print(f"✓ Remaining to fetch: {len(entities_df)}")

        total = len(entities_df)
        successful = 0
        failed = 0

        endpoint_name = "/match/default (batched)" if use_match_endpoint else "/entities (individual)"
        estimated_calls = (total // batch_size + 1) if use_match_endpoint else total

        print(f"\nStarting entity fetch for {total} unique entities")
        print(f"Endpoint: {endpoint_name}")
        print(f"Output file: {self.output_file}")
        print(f"Rate limit delay: {rate_limit_delay}s")
        print(f"Estimated API calls: {estimated_calls}")
        print("=" * 60)

        start_time = time.time()

        # Use append mode if resuming
        file_mode = 'a' if resume else 'w'

        with open(self.output_file, file_mode) as f:
            if use_match_endpoint:
                # BATCHED APPROACH using /match/default
                entity_list = list(entities_df.itertuples())
                total_batches = (len(entity_list) + batch_size - 1) // batch_size

                for batch_num in range(total_batches):
                    start_idx = batch_num * batch_size
                    end_idx = min(start_idx + batch_size, len(entity_list))
                    batch = entity_list[start_idx:end_idx]

                    print(f"\n[Batch {batch_num + 1}/{total_batches}] Processing entities {start_idx + 1}-{end_idx}")

                    # Fetch batch (pass the actual row objects, not just IDs)
                    batch_results = self.batch_match_entities(batch, batch_size=len(batch))

                    # Save results
                    for row in batch:
                        entity_id = row.entity_id
                        match_data = batch_results.get(entity_id)

                        if match_data:
                            full_record = {
                                "entity_id": entity_id,
                                "entity_name": row.entity_name,
                                "entity_schema": row.entity_schema,
                                "entity_data": match_data,
                                "fetched_at": datetime.now().isoformat()
                            }
                            f.write(json.dumps(full_record) + '\n')
                            f.flush()
                            successful += 1
                            print(f"  ✓ {row.entity_name}")
                        else:
                            error_record = {
                                "entity_id": entity_id,
                                "entity_name": row.entity_name,
                                "entity_schema": row.entity_schema,
                                "entity_data": None,
                                "error": "Failed to match entity",
                                "fetched_at": datetime.now().isoformat()
                            }
                            f.write(json.dumps(error_record) + '\n')
                            f.flush()
                            failed += 1
                            print(f"  ✗ {row.entity_name}: No match")

                    # Progress
                    processed = min(end_idx, total)
                    elapsed = time.time() - start_time
                    print(f"  Progress: {processed}/{total} | API calls: {self.api_calls} | Success: {successful} | Failed: {failed}")

                    # Rate limiting between batches
                    if batch_num < total_batches - 1:
                        time.sleep(rate_limit_delay)

            else:
                # INDIVIDUAL APPROACH using /entities
                for idx, row in enumerate(entities_df.itertuples(), 1):
                    entity_id = row.entity_id
                    entity_name = row.entity_name
                    entity_schema = row.entity_schema

                    print(f"\n[{idx}/{total}] {entity_name} ({entity_schema})")

                    # Fetch entity
                    entity_data = self.fetch_entity_direct(entity_id, max_retries=3)

                    if entity_data:
                        full_record = {
                            "entity_id": entity_id,
                            "entity_name": entity_name,
                            "entity_schema": entity_schema,
                            "entity_data": entity_data,
                            "fetched_at": datetime.now().isoformat()
                        }
                        f.write(json.dumps(full_record) + '\n')
                        f.flush()
                        successful += 1
                        print(f"  ✓ Fetched successfully")
                    else:
                        error_record = {
                            "entity_id": entity_id,
                            "entity_name": entity_name,
                            "entity_schema": entity_schema,
                            "entity_data": None,
                            "error": "Failed to fetch entity",
                            "fetched_at": datetime.now().isoformat()
                        }
                        f.write(json.dumps(error_record) + '\n')
                        f.flush()
                        failed += 1

                    # Progress
                    elapsed = time.time() - start_time
                    avg_time = elapsed / idx
                    remaining = (total - idx) * avg_time
                    print(f"  Progress: {idx}/{total} | API calls: {self.api_calls} | Success: {successful} | Failed: {failed}")
                    print(f"  Elapsed: {elapsed/60:.1f}m | ETA: {remaining/60:.1f}m")

                    # Rate limiting
                    if idx < total:
                        time.sleep(rate_limit_delay)

        # Final summary
        elapsed = time.time() - start_time
        print("\n" + "=" * 60)
        print("ENTITY FETCH COMPLETE")
        print(f"Total entities processed: {total}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total API calls: {self.api_calls}")
        print(f"Time elapsed: {elapsed/60:.1f} minutes")
        print(f"Results saved to: {self.output_file}")

        return {
            'successful': successful,
            'failed': failed,
            'total_api_calls': self.api_calls
        }
