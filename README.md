# EcoSense AI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://ecosense-ai-aljaradi.streamlit.app/)

Maintained by [Ahmed Aljaradi](https://github.com/Ahmed-Aljaradi).

EcoSense AI estimates room occupancy from the environmental sensors it chooses to read. At each step, it predicts if calibrated confidence is high enough, acquires the most informative affordable sensor group, or abstains after exhausting the budget or available sensors.

On 2,045 chronological UCI test rows, adaptive acquisition used **85.4% less simulated sensor cost** than full acquisition. Forced accuracy was **86.94%** versus **88.02%**. Fixed ordering achieved similar savings and slightly better forced accuracy and macro F1 than adaptive acquisition on this split.

## User Guide

[Download EcoSense AI — User Guide & Technical Overview (PDF)](docs/EcoSense_AI_User_Guide.pdf) for the dashboard walkthrough, worked examples, and local setup instructions.

## Dashboard

![Acquisition lab showing the sensor reads, confidence trace, estimated savings, and final prediction](docs/acquisition-lab.png)

![Benchmark dashboard showing model performance against cost, risk against coverage, and measured metrics](docs/benchmark-results.png)

The acquisition screenshot shows test row 200. The Streamlit lab can replay a test row step by step, switch among four policies, cap the spend, change the confidence threshold, disable sensor groups, and perturb light and CO₂ readings. The benchmark tab presents the recorded experiments and a nominal risk–coverage sweep.

## Run locally

Use Python 3.12 to reproduce the benchmark environment. The hosted demo also supports Python 3.14. Training and inference run on CPU. The dashboard downloads the public UCI ZIP on first use and caches the CSV in `data/`. It reuses the compact model from the published benchmark and caches the initialized model across sessions. If no matching model is available, it fits and calibrates a model using the original chronological protocol. Models from local experiments stay in `artifacts/`.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` in place of `.venv\Scripts\python.exe`. To reproduce training and evaluation together, run `python -m ecosense.experiment all`. To train without benchmarking, use `python -m ecosense.experiment train` in the project environment. To reuse the trained artifact, use `python -m ecosense.experiment benchmark`. This rewrites the measured [benchmark JSON](results/benchmark.json), and latency will vary by machine.

Run the offline checks with `python -m unittest discover -s tests -v`. GitHub Actions runs the same checks on Ubuntu.

## Architecture

```mermaid
flowchart LR
    data["Timestamp-sorted UCI data"] --> train["Train · sensor encoders and class likelihoods"]
    data --> validate["Validation · choose encoder size"]
    train --> validate
    validate --> calibrate["Calibration · fit temperature"]
    data --> reader["Test row · on-demand reader"]
    calibrate --> agent["Policy · posterior, uncertainty, cost"]
    agent -->|"Request one group"| reader
    reader -->|"Return requested channels"| agent
    agent --> done["Predict or abstain"]
    done --> out["Benchmark and Streamlit replay"]
```

Five sensor groups cover 15 raw channels. The simulated cost per read is **1** for PIR motion, **1.5** for light, **2** for temperature, **3** for sound, and **5** for CO₂. Full acquisition costs **12.5 units**. Date and time are used for splitting and display. The published CO₂ slope is excluded because the dataset description does not establish that its window is strictly trailing.

A small supervised tree discretizes each group into a categorical reading. A Laplace-smoothed categorical Naive Bayes model marginalizes unread groups by omitting their likelihood terms. Validation chooses between 3 and 5 maximum leaves by mean forced macro F1 across all 31 nonempty masks. A single temperature is fit on the calibration partition by minimizing negative log-likelihood across all 32 masks, with equal mask weight. It improved calibration-set NLL from **0.4249** to **0.4205** at temperature **1.168**.

For an affordable group \(s\) and current observations \(o\), the adaptive policy ranks groups by
`[H(Y | o) − Σ_z P(z | o) H(Y | o, z)] / cost(s)`.
Here each possible reading \(z\) is a tree leaf and class-conditioned likelihoods supply the hypothetical probabilities. The raw generative posterior drives this calculation. The calibrated posterior controls stopping after at least one group has been read. The policy receives an on-demand reader and can only obtain a row's measurements by requesting that group.

## Evaluation

The 10,129 rows come from one room in two recording periods. The median training interval is 31 seconds. Whole-date boundaries reserve the later January session as the test set. A 16:30 cutoff on December 23 separates validation and calibration. Training, selection, and calibration finish before the first January test row. The [benchmark JSON](results/benchmark.json) records exact timestamps, class counts, feature ranges, and the CSV hash.

| Partition | Dates | Rows | Occupancy counts for 0 / 1 / 2 / 3 |
| --- | --- | ---: | --- |
| Train | Dec 22, 2017 | 1,462 | 637 / 205 / 257 / 363 |
| Validation | Dec 23, before 16:30 | 1,912 | 1,518 / 238 / 156 / 0 |
| Calibration | Dec 23, 16:30 through Dec 26 | 4,710 | 4,322 / 16 / 242 / 130 |
| Test | Jan 10–11, 2018 | 2,045 | 1,751 / 0 / 93 / 201 |

All four primary policies share the fitted model, 80% confidence threshold, and 12.5-unit budget. Full reads every available group before applying the threshold. Random uses a reproducible per-row random order and pools results over five seeds. Fixed follows global mutual information at the empty state. Adaptive recomputes the expected entropy reduction per cost unit after each read.

| Test policy | Accuracy | Macro F1 | Mean cost | Mean groups | Coverage | Selective risk | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 88.02% | 0.337 | 12.50 | 5.00 | 90.66% | 4.64% | 0.117 |
| Random | 87.00% | 0.335 | 5.54 | 2.29 | 96.92% | 11.10% | 0.085 |
| Fixed | 87.09% | 0.345 | 1.83 | 1.13 | 98.53% | 11.81% | 0.039 |
| Adaptive | 86.94% | 0.337 | 1.83 | 1.12 | 98.24% | 11.85% | 0.031 |

Accuracy and macro F1 use the forced class prediction for every row, including abstentions. Macro F1 averages labels 0–3 with zero for undefined class F1, so the absent class 1 has zero F1 on this test set. Coverage is the accepted fraction and selective risk is the error rate among accepted predictions. Latency measures warmed CPU wall-clock time per row, including record reads, encoding, policy logic, and trace construction. It excludes file I/O, model initialization, and browser rendering. The JSON also records 95th-percentile latency and the fraction that was both correct and accepted.

The always-empty accuracy is **85.62%**, which helps explain the gap between accuracy and macro F1. A separate standardized logistic regression using all 15 channels reached **90.12%** accuracy and **0.465** macro F1, illustrating the cost of the simpler shared partial model. At the main operating point adaptive accepted more cases than full acquisition, with a higher error rate among accepted cases. Its cost advantage over fixed ordering was negligible.

### Robustness

The scenarios replay the same test rows without retraining or recalibration. Light outage marks the group unavailable before acquisition. Measurement shift multiplies all light channels by 0.55 and adds 150 ppm to CO₂ whenever those groups are read.

| Adaptive scenario | Accuracy | Macro F1 | Mean cost | Mean groups | Coverage | Selective risk | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 86.94% | 0.337 | 1.83 | 1.12 | 98.24% | 11.85% | 0.031 |
| Light outage | 86.11% | 0.340 | 5.03 | 2.29 | 91.39% | 8.13% | 0.041 |
| Measurement shift | 86.31% | 0.290 | 1.88 | 1.14 | 96.53% | 11.30% | 0.028 |

Adaptive used more groups when light was unavailable. Under the simulated measurement shift, adaptive macro F1 fell from 0.337 to 0.290. The JSON contains all four policies in all three scenarios.

## Limitations

- One room, one later recording session, and temporal correlation limit generalization. The validation set contains no class 3 rows, and the test set contains no class 1 rows.
- Naive Bayes assumes conditional independence between sensor groups. Correlated groups can produce overconfidence. The global temperature can miss mask-specific errors and has no coverage guarantee under shift.
- The costs are illustrative simulated units. Energy, carbon, sensor warm-up, physical read latency, and hardware failure detection were outside the experiment.

## Dataset and references

- Singh, A. and Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5P605) · [UCI dataset card](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Ma et al. (2019). *EDDI: Efficient Dynamic Discovery of High-Value Information with Partial VAE*. ICML. [Paper](https://proceedings.mlr.press/v97/ma19c.html).
- Guo et al. (2017). *On Calibration of Modern Neural Networks*. ICML. [Paper](https://proceedings.mlr.press/v70/guo17a.html).
- Geifman and El-Yaniv (2017). *Selective Classification for Deep Neural Networks*. NeurIPS. [Paper](https://arxiv.org/abs/1705.08500).
- Schwartz et al. (2019). *Green AI*. [Paper](https://arxiv.org/abs/1907.10597).

Original project code is available under the [MIT License](LICENSE).
