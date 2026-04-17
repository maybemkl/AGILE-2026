"""Parsers for extracting vessel and entity data from OpenSanctions API responses."""

import pandas as pd
import json
import os
from typing import Dict, List, Set

def extract_vessel_entities(entity_data: Dict, imo: str) -> Dict:
    """
    Extract all associated entities (owners, operators, managers, etc.) from a vessel's full entity data
    
    Args:
        entity_data: Full entity data from API (the 'full_entity' field)
        imo: IMO number of the vessel
    
    Returns:
        Dictionary with vessel info and all associated entities
    """
    props = entity_data.get('properties', {})
    
    result = {
        'vessel_imo': imo,
        'vessel_name': entity_data.get('caption'),
        'vessel_id': entity_data.get('id'),
        'vessel_flag': props.get('flag', [''])[0] if 'flag' in props else None,
        'vessel_topics': props.get('topics', []),
        'entities': []
    }
    
    # Fields that contain related entities
    entity_fields = [
        'owner',
        'registeredOwner', 
        'beneficialOwner',
        'operator',
        'manager',
        'technicalManager',
        'shipManager',
        'ownershipAsset'  # Special case - nested structure
    ]
    
    # Extract entities from direct fields
    for field in entity_fields:
        if field == 'ownershipAsset':
            # Special handling for ownership records
            if field in props:
                for ownership_record in props[field]:
                    if isinstance(ownership_record, dict):
                        ownership_props = ownership_record.get('properties', {})
                        
                        # Extract owners from ownership record
                        owners = ownership_props.get('owner', [])
                        for owner in owners:
                            if isinstance(owner, dict) and 'id' in owner:
                                entity_info = {
                                    'relationship_type': 'ownership',
                                    'role': ownership_props.get('role', [''])[0] if 'role' in ownership_props else 'owner',
                                    'entity_id': owner.get('id'),
                                    'entity_name': owner.get('caption'),
                                    'entity_schema': owner.get('schema'),
                                    'entity_country': owner.get('properties', {}).get('country', [''])[0] if 'country' in owner.get('properties', {}) else None,
                                    'entity_topics': owner.get('properties', {}).get('topics', []),
                                    'entity_datasets': owner.get('datasets', []),
                                    'start_date': ownership_props.get('startDate', [''])[0] if 'startDate' in ownership_props else None,
                                    'end_date': ownership_props.get('endDate', [''])[0] if 'endDate' in ownership_props else None,
                                    'ownership_record_id': ownership_record.get('id')
                                }
                                result['entities'].append(entity_info)
        
        elif field in props:
            # Direct entity references
            entities = props[field]
            for entity in entities:
                if isinstance(entity, dict) and 'id' in entity:
                    entity_info = {
                        'relationship_type': field,
                        'role': field,
                        'entity_id': entity.get('id'),
                        'entity_name': entity.get('caption'),
                        'entity_schema': entity.get('schema'),
                        'entity_country': entity.get('properties', {}).get('country', [''])[0] if 'country' in entity.get('properties', {}) else None,
                        'entity_topics': entity.get('properties', {}).get('topics', []),
                        'entity_datasets': entity.get('datasets', []),
                        'start_date': None,
                        'end_date': None,
                        'ownership_record_id': None
                    }
                    result['entities'].append(entity_info)
    
    return result


def extract_all_vessel_entities(input_file: str) -> List[Dict]:
    """
    Extract entities from all vessels in a file
    
    Args:
        input_file: JSONL file with full entity data
    
    Returns:
        List of vessel entity dictionaries
    """
    all_vessels = []
    
    print(f"Extracting entities from: {input_file}")
    
    with open(input_file, 'r') as f:
        for line in f:
            record = json.loads(line)
            
            if record.get('full_entity'):
                vessel_entities = extract_vessel_entities(
                    record['full_entity'],
                    record.get('imo')
                )
                all_vessels.append(vessel_entities)
    
    print(f"Extracted entities from {len(all_vessels)} vessels")
    
    # Count total entities
    total_entities = sum(len(v['entities']) for v in all_vessels)
    print(f"Total entity relationships: {total_entities}")
    
    return all_vessels


def entities_to_dataframe(vessel_entities_list: List[Dict]) -> pd.DataFrame:
    """
    Convert vessel entities to a DataFrame with one row per entity occurrence
    
    Args:
        vessel_entities_list: List of vessel entity dictionaries from extract_all_vessel_entities
    
    Returns:
        DataFrame with one row per vessel-entity relationship
    """
    rows = []
    
    for vessel_data in vessel_entities_list:
        vessel_imo = vessel_data['vessel_imo']
        vessel_name = vessel_data['vessel_name']
        vessel_id = vessel_data['vessel_id']
        vessel_flag = vessel_data['vessel_flag']
        vessel_topics = vessel_data['vessel_topics']
        
        for entity in vessel_data['entities']:
            row = {
                # Vessel information
                'vessel_imo': vessel_imo,
                'vessel_name': vessel_name,
                'vessel_id': vessel_id,
                'vessel_flag': vessel_flag,
                'vessel_topics': ';'.join(vessel_topics) if vessel_topics else '',
                
                # Relationship information
                'relationship_type': entity['relationship_type'],
                'role': entity['role'],
                'start_date': entity['start_date'],
                'end_date': entity['end_date'],
                
                # Entity information
                'entity_id': entity['entity_id'],
                'entity_name': entity['entity_name'],
                'entity_schema': entity['entity_schema'],
                'entity_country': entity['entity_country'],
                'entity_topics': ';'.join(entity['entity_topics']) if entity['entity_topics'] else '',
                'entity_datasets': ';'.join(entity['entity_datasets']) if entity['entity_datasets'] else '',
                
                # Additional metadata
                'ownership_record_id': entity['ownership_record_id']
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    
    print(f"\nDataFrame created: {len(df)} rows")
    print(f"Unique vessels: {df['vessel_imo'].nunique()}")
    print(f"Unique entities: {df['entity_id'].nunique()}")
    
    # Show relationship type breakdown
    print(f"\nRelationship types:")
    print(df['relationship_type'].value_counts())
    
    return df


def get_entity_summary_stats(df: pd.DataFrame) -> None:
    """Print summary statistics about entities: top entities by vessel count,
    country breakdown, and role distribution.

    Args:
        df: DataFrame produced by entities_to_dataframe, with one row per
            vessel-entity relationship.
    """
    print("\n" + "="*60)
    print("ENTITY SUMMARY STATISTICS")
    print("="*60)
    
    # Entities with most vessels
    entity_vessel_counts = df.groupby(['entity_id', 'entity_name']).agg({
        'vessel_imo': 'count',
        'entity_country': 'first',
        'relationship_type': lambda x: ', '.join(x.unique())
    }).reset_index()
    entity_vessel_counts.columns = ['entity_id', 'entity_name', 'vessel_count', 'country', 'relationships']
    entity_vessel_counts = entity_vessel_counts.sort_values('vessel_count', ascending=False)
    
    print(f"\nTop 10 entities by number of vessels:")
    print(entity_vessel_counts.head(10).to_string(index=False))
    
    # Country breakdown
    print(f"\nTop countries by entity count:")
    country_counts = df['entity_country'].value_counts().head(10)
    print(country_counts)
    
    # Role breakdown
    print(f"\nRole distribution:")
    role_counts = df['role'].value_counts()
    print(role_counts)
    
def deduplicate_entity_file(input_file="data/entity_full_data.jsonl", output_file=None):
    """
    Remove duplicate entity records, keeping only the latest for each entity_id
    
    Args:
        input_file: JSONL file with entity data
        output_file: Output file (if None, overwrites input_file)
    """
    if output_file is None:
        output_file = input_file
    
    print(f"Deduplicating: {input_file}")
    
    # Load all records, keeping only the latest for each entity_id
    latest_records = {}
    
    with open(input_file, 'r') as f:
        for line in f:
            record = json.loads(line)
            entity_id = record.get('entity_id')
            
            if entity_id:
                # Keep the latest record (overwrites previous)
                latest_records[entity_id] = record
    
    # Write back deduplicated records
    temp_file = output_file + '.tmp'
    with open(temp_file, 'w') as f:
        for record in latest_records.values():
            f.write(json.dumps(record) + '\n')
    
    # Replace original file
    os.replace(temp_file, output_file)
    
    print(f"✓ Deduplicated to {len(latest_records)} unique entities")
    
    # Count successes vs failures
    successful = sum(1 for r in latest_records.values() if r.get('entity_data'))
    failed = sum(1 for r in latest_records.values() if not r.get('entity_data'))
    
    print(f"  - Successful: {successful}")
    print(f"  - Failed: {failed}")
    
    return len(latest_records)