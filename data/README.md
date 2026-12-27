# Dataset: SGCC electricity theft (not committed to Git)

Source: https://github.com/henryRDlab/ElectricityTheftDetection

1. Download `data.z01`, `data.z02` and `data.zip` from that page into this folder.
2. From the project root run: `python -m src.data_loader`  (creates `data/data.csv`, about 175 MB).

Contents: 42,372 customers, daily kWh from 2014-01-01 to 2016-10-31 (1,034 date columns),
`FLAG` = 1 (theft, 3,615 customers) or 0 (38,757). About 25.6% of readings are missing.

Cite: Zheng et al., "Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection
to Secure Smart Grids", IEEE Trans. Industrial Informatics 14(4), 2018.
