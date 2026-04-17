"""Data loading and extraction utilities for shadow fleet analysis."""

import json
import numpy as np

def load_fleet(path: str) -> list[dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

def extract_data_from_fleet(fleet_j: list[dict]) -> tuple[list, list, list, dict, list, list]:
    missing_flags: list[str] = []
    missing_past_flags: list[str] = []
    flags: list[list[str]] = []
    past_to_present_flags: dict[str, dict] = {}
    build_dates: list[int] = []
    imos: list[str] = []

    for ship in fleet_j:
        properties = ship['full_entity']['properties']
        imo: str = ship['imo']
        imos.append(imo)

        flag = properties.get('flag')
        if flag is None:
            missing_flags.append(imo)

        if 'pastFlags' in properties:
            past_flags: list[str] = properties['pastFlags']
            if flag is not None:
                flags.append(list(set(flag + past_flags)))
                past_to_present_flags[imo] = {'flag': flag, 'past_flags': past_flags}
                if 'grossRegisteredTonnage' in properties:
                    past_to_present_flags[imo]['gross_tonnage'] = properties['grossRegisteredTonnage']
                if 'buildDate' in properties:
                    build_date = int(properties['buildDate'][0][:4])
                    past_to_present_flags[imo]['buildDate'] = build_date
                    build_dates.append(build_date)
            else:
                flags.append(past_flags)
        else:
            missing_past_flags.append(imo)
            if flag is not None:
                flags.append(flag)

    return missing_flags, missing_past_flags, flags, past_to_present_flags, build_dates, imos

def extract_types_and_tonnages(fleet_j: list[dict]) -> tuple[list[str], list[int], int, list]:
    types: list[str] = []
    tonnages: list[int] = []
    tonnage_misses: int = 0
    descriptions: list = []

    for ship in fleet_j:
        properties = ship['full_entity']['properties']
        types.extend(properties['type'])
        descriptions.append(properties['description'])
        if 'grossRegisteredTonnage' in properties:
            tonnages.append(int(properties['grossRegisteredTonnage'][0]))
        else:
            tonnage_misses += 1

    return types, tonnages, tonnage_misses, descriptions

def get_median_flags(past_to_present_flags: dict, entity: str = 'flag') -> np.float64:
    """Return the median number of flags per vessel for a given entity type.

    Args:
        past_to_present_flags: Dict keyed by IMO, each value containing 'flag'
            and 'past_flags' lists (as built by extract_data_from_fleet).
        entity: Key to count within each vessel dict (e.g. 'flag' or 'past_flags').

    Returns:
        Median count across all vessels as a numpy float64.
    """
    return np.median([len(entry[entity]) for entry in past_to_present_flags.values()])