# Progress

- [x] Load and profile the UCI dataset, then reserve the January recording session for chronological testing.
- [x] Train the partial categorical model, choose encoder size on validation, and fit temperature on calibration.
- [x] Benchmark all four policies and record nominal, light-outage, and measurement-shift results.
- [x] Build and verify the Streamlit replay and benchmark views. Capture screenshots from the running dashboard.
- [x] Pass 10 offline tests and configure GitHub Actions.

The model and raw dataset are local caches. The versioned benchmark JSON records the dataset checksum, split sizes, environment, and measured results. Costs are simulated per sensor group. The January test set has no class-1 observations.

No local implementation tasks remain. Publication and CI records are available in the [GitHub repository](https://github.com/Ahmed-Aljaradi/ecosense-ai/actions).
