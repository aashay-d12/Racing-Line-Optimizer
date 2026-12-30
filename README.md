# APEX • Racing Line Optimizer

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://racing-line-optimizer-suudbpnmb9krtrgeqwtm9d.streamlit.app/)

APEX simulates a flying lap on a closed circuit, optimizes the racing line and compares the result with historical qualifying telemetry. The default Silverstone run takes **1:26.404**, 0.585 seconds slower than George Russell's 2024 qualifying lap. The previous simulator took 1:47.992. The new model still misses individual corner speeds.

## Run locally

Clone the repository and run these commands from the project root on Windows with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux or macOS, use `python3 -m venv .venv`, activate with `source .venv/bin/activate` and run the same pip and Streamlit commands with `python`. The first run compiles the velocity solver. For a standalone replay, download and open [Silverstone.html](Silverstone.html).

## Compare a lap

1. Start on Silverstone with the F1 preset. Use Replay to compare the optimized path to the centreline. A negative gap means the car arrived earlier. Head to head compares vehicle presets.
2. In Validation choose OpenF1, 2024, and **Load recorded lap**. Leave the car number blank to use the fastest available timed lap, or enter a number such as 63. This selection searches all qualifying segments and may differ from the grid pole after deletions, penalties or changes in track conditions.
3. Inspect the speed overlay, sector estimates, apex speeds and brake onset distances. Enable the driver replay to see recorded timing projected onto the simulated path by normalized distance. The ghost does not reconstruct the driver's exact lateral position.
4. FastF1 and CSV imports remain available. CSV needs Distance in metres and Speed in km/h. Optional Time and LapTime are seconds. Brake can be boolean or positive when applied. Match start lines before interpreting the comparison.
5. Calibration shows the frozen study for the default setup. Solvers compares differential evolution, genetic search and particle swarm using the same initial population. Stint uses an illustrative fuel and tyre model.

## Phase 5 validation

[Results for all 27 laps](validation.csv) · [Fitted parameters](racing/fit.json) · [Solver benchmark](benchmark.csv)

The study uses 8,651 samples from nine circuits in 2023–25. One fixed F1 car produces one prediction per circuit. All recorded laps are included regardless of weather. Statistics are unweighted means across laps.

| Evaluation set | Laps | Mean absolute lap error | Mean speed RMSE |
|---|---:|---:|---:|
| Fit, 2023–24 | 8 | 1.37% | 16.35 km/h |
| Same circuits, 2025 | 4 | 2.10% | 16.62 km/h |
| Silverstone, Spa and Interlagos | 9 | 3.62% | 16.85 km/h |
| Melbourne and Monaco, estimated widths | 6 | 1.68% | 22.39 km/h |

Monza, Austin, Bahrain and Suzuka supplied the eight fit laps. Silverstone was a known engineering test case throughout development, excluded from the numerical fit. These are retrospective comparisons. The nine circuit holdout laps miss both the 3% mean error and 15 km/h RMSE goals. The largest error is Interlagos 2024, where the model ran 16.83% faster than the wet qualifying reference. The simulator does not model weather, banking, elevation, gear shifts, ERS or year-specific regulations. DRS uses a speed and curvature heuristic.

### How the model works

- **Geometry.** Periodic splines resample the centreline by chord distance at roughly 5 m intervals. Widths use the narrower side. A sequence of bounded quadratic programs minimizes bending and steering changes, with extra weight on sharp corners. Candidate lines leave a metre of clearance at sampled cross-sections. Clearance between stations is approximate. Custom CSV files use x,y,width in metres or x_m,y_m,w_tr_right_m,w_tr_left_m.
- **Dynamics.** The periodic forward and backward passes use an adaptive internal mesh of up to 1 m in corners and 3 m on straights. Load-sensitive grip, a friction ellipse, power-limited thrust, aerodynamic drag and speed-sensitive braking constrain velocity. Halving and quartering the integration step changed the reported lap totals by less than 0.09 s at the finest setting. This tests the integrator at fixed geometry.
- **Search.** The centreline and a common minimum-bend path seed each solver. Smooth perturbations taper near track edges. The default run uses 30 controls, 12 candidates, 12 generations and seed 42. The benchmark repeats this with seeds 43 and 44. Most of the gain over the centreline comes from the shared geometry step. Preserve tyres adds 0.00015 times integrated lateral acceleration over distance as a proxy for tyre work.
- **Calibration.** Bounded least squares fits seven effective parameters on fixed minimum-bend paths. The loss combines lap time and speed at 250 progress samples with prior regularization and a penalty for excessive grip at 90 m/s. Braking and power reached lower bounds. The estimates should not be interpreted as measured hardware specifications.
- **Metrics.** The final validation reruns default DE. Before-fit columns reuse the same optimized line with the original parameters in the new engine. Speed metrics use 1,000 equally spaced lap fractions with no fitted timing shift. Apex MAE uses simulated speed minima. Braking compares the last onset in the preceding 7% of a lap when both traces have one. Sector boundaries are estimated from recorded split times and integrated distance.

### Reproduce

```sh
python -m pytest -q tests
python calibrate.py --export telemetry
python benchmark.py --seeds 42 43 44
python main.py --track silverstone_real --vehicle f1 --friction-circle --quick --no-show
```

Calibration requires network access on first use. It caches historical responses in ~/.cache/apex-openf1 and rewrites racing/fit.json and validation.csv. The optional export contains time, speed, integrated distance, throttle, brake, RPM, gear, DRS, interpolated position, lap and split metadata. Session IDs are in racing/openf1.py. Use --stage evaluate to rerun the report without fitting. Benchmark runtimes depend on hardware.

### Data and attribution

- [OpenF1](https://openf1.org/docs/) supplies historical lap, car and location data. Raw session responses remain local. [FastF1](https://docs.fastf1.dev/) is a separate optional reference source in the UI.
- [TUMFTM racetrack database](https://github.com/TUMFTM/racetrack-database/tree/e59595d1f3573b30d1ded6a08984935b957688e0) provides track maps based on © OpenStreetMap contributors. Sakhir, SaoPaulo and Suzuka CSVs are included under [LGPL-3.0](tracks/LICENSE-TUM.txt). The earlier Melbourne map remains selectable as a legacy layout.
- Melbourne GP and Monaco GP use projected, smoothed [F1 Circuits](https://github.com/bacinger/f1-circuits) maps by Tomislav Bacinger under the [MIT license](tracks/LICENSE-maps.md). Start indices use position alignment to 2023 laps. Widths of 12 m and 9 m respectively are assumptions. Neither circuit is used for parameter fitting.
