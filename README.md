# Flags of Deceit: Re-Flagging Trends among Sanctioned Ships in the Russian Shadow Fleet

This repo contains code and data for the paper *"Flags of Deceit: Re-Flagging Trends among Sanctioned Ships in the Russian Shadow Fleet"* to be presented at AGILE 2026 in Tartu, Estonia. A preprint of the paper can be found [here](https://sciencespo.hal.science/view/index/docid/5601648).

## Overview

Using open data from OpenSanctions, we construct a directed network of flag transitions in the sanctioned Russian Shadow fleet, complemented by Bayesian statistical models of vessel age and tonnage by flag.

## Data

Data is collected from [OpenSanctions](https://www.opensanctions.org/datasets/maritime/) using the maritime sanctions dataset. The pipeline:

1. Download the maritime CSV (`os_vessel_batches.py`)
2. Match vessels by IMO number against the `mare.shadow` topic (`os_vessel_entities.py`)
3. Fetch full entity records for matched vessels (`os_other_entities.py`)

The data used for the paper is found in `data/shadow_fleet_full_entities.jsonl`. 

## Structure

```
py/
  data.py                      # Data loading and extraction
  models.py                    # Bayesian models and network statistics
  networks.py                  # Network construction and visualization
  plots.py                     # All figures
  open_sanctions/
    downloaders.py           # OpenSanctions API downloaders
    parsers.py                 # Entity parsers
notebooks/
  01_paper.ipynb               # Main analysis notebook
  02_extra_plots.ipynb         # Plots that were not used in the paper
figs/                          # Output figures
```

## Reproducing the Analysis

```bash
pip install -r requirements.txt
```

The paper results can be reproduced by running the main notebook:

```bash
jupyter lab 01_paper.ipynb
```

## Requirements

- Python 3.10+
- PyMC, ArviZ, NumPy, Pandas, NetworkX, Matplotlib, Cartopy
- An OpenSanctions API key set in a  `.env` file

## License

MIT

## Citation

```
@inproceedings{brunila2026flags,
  title={Flags of Deceit: Re-Flagging Trends among Sanctioned Ships in the Russian Shadow Fleet},
  author={Brunila, Mikael},
  booktitle={AGILE 2026},
  year={2026}
}
```