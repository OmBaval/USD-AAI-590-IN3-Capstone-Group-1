# Dataset provenance, attribution, and license notice

## Source

This project uses selected compressed CSV subset files derived from the Kyoto-2006+ network-traffic dataset distributed with the AnoShift benchmark.

The official dataset record is:

- **Title:** AnoShift: A distribution shift benchmark for unsupervised anomaly detection
- **Creators:** Marius Dragoi, Elena Burceanu, Emanuela Haller, Andrei Manolache, and Florin Brad
- **Repository:** <https://github.com/bit-ml/AnoShift>
- **Zenodo record:** <https://doi.org/10.5281/zenodo.7311018>
- **Dataset record license:** BSD 3-Clause Clear, as stated on the Zenodo record consulted for this repository update.

The Zenodo record describes the original downloadable archive as 8.1 GB. The 20 compressed CSV files in this project are the supplied subset files used by this implementation; they are not a copy of the complete 8.1 GB archive.

## Attribution

Please cite the benchmark and dataset using the official AnoShift paper and dataset record. The canonical publication details and citation should be taken from the official AnoShift repository and Zenodo record.

## Changes made by this project

The project uses the supplied compressed CSV files as inputs to its preprocessing and sampling pipeline. The experiment code selects the relevant feature and label columns, filters the documented labels, samples training/evaluation observations, and derives a binary anomaly target for model evaluation.

The project does not claim ownership of the underlying dataset.

## Redistribution

The Zenodo record identifies the dataset license as **BSD 3-Clause Clear**. Before publishing or redistributing the included subset files, verify that the files in this repository are in fact derived from that exact Zenodo dataset release and that any separate source-specific notices or conditions are preserved.

If provenance cannot be confirmed, or if a file has a different source or license, remove that file from the public repository and provide a download/preparation script or instructions instead. Do not assume that a file is redistributable solely because it was available in a working directory.

## Integrity

The repository includes `docs/data_sha256_manifest.csv` with recorded file sizes and SHA-256 checksums, where available. Recompute the manifest after any file replacement; do not edit checksum values manually.
