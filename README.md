# APEX • Racing Line Optimizer

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://racing-line-optimizer-suudbpnmb9krtrgeqwtm9d.streamlit.app/)

Phase 4 working copy based on aashay-d12/Racing-Line-Optimizer. This package contains the runnable app, circuits, Python modules, CLI, tests and benchmark results. It does not contain Git history.

## Start on Windows

Extract the archive and open PowerShell in the folder containing app.py. Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux or macOS, create a virtual environment with python3 -m venv .venv, activate it with source .venv/bin/activate and run the install and launch commands with python. Run commands from this directory so Streamlit loads the included theme. You can open Silverstone.html directly in a browser without Python.

## Explore a lap

- Replay opens on Silverstone. Press Play, change camera, drag the timeline and compare the lime car to the cyan ghost. A negative delta means the selected car arrived earlier at the same track cross-section. The ghost stops at its finish. Head to head lets you race a stock preset. The overhead drawings are generic and enlarged at low zoom. The cars do not collide.
- Telemetry displays speed, acceleration, braking zones and cumulative gap. Export the simulated lap to CSV. Import a circuit from the sidebar with x,y,width in metres (full width), or x_m,y_m,w_tr_right_m,w_tr_left_m. Supply a single closed course in travel order with evenly spaced points and no repeated endpoint.
- Solvers compares differential evolution, tournament-selection genetic search and particle swarm. The three use the same seeded initial population, including zero offsets, and a fixed number of evaluations. Every sampled line reserves one metre from each edge at track samples. Interpolation between samples is approximate. Fastest lap minimizes time. Preserve tyres adds 0.00015 times the sum of lateral acceleration times segment length. This is a load proxy, not measured wear. The Pareto chart shows the non-dominated samples visited by the selected solver.
- Stint estimates the trade-off between fuel burn and tyre degradation with a fixed line. Vehicle mass excludes added stint fuel. Fuel and tyre values are illustrative.
- Validation accepts FastF1 sessions where available or one lap per CSV with Distance in metres, Speed in km/h, optional Time (elapsed seconds), LapTime (total seconds) and Brake (boolean). Include both start and finish. A local check is to import a lap from Telemetry without changing the setup. This should yield zero error. Live FastF1 retrieval requires network access and provider availability. No recorded data is bundled.

### Interpreting validation

Check circuit layout, direction and timing-line position first. The reference position setting is the location on the recorded lap corresponding to the simulated start. Comparisons interpolate onto 1,000 equal lap fractions. Lap error is simulated minus recorded seconds. MAE and RMSE measure speed error in km/h. The table samples reference speed at simulated speed minima. Brake onset uses the recorded brake signal when present, otherwise deceleration above 2 m/s². Blanks mean no onset detected within the previous 7% of the lap. Reversing direction only helps diagnose coordinate ordering. It cannot turn an opposite-direction lap into a valid run.

The F1 preset uses 16.2 m/s² mechanical lateral capacity, a 0.72 tyre load exponent and 740 kW power. These are engineering assumptions. The model uses a planar trajectory, approximate friction coupling, curvature-triggered DRS and a fixed top speed. It omits elevation, detailed suspension, gear changes and tyre temperature. Physical accuracy against a real session has not been established.

## Reproduce the checks

With the environment activated, run these commands.

```sh
python -m pytest -q tests
python benchmark.py --seeds 42 43 44
python main.py --track silverstone_real --vehicle f1 --quick --friction-circle --no-show
```

The bundled benchmark.csv contains 27 measured runs. Each used the F1 preset, friction circle, 300 circuit samples, 30 controls, 12 candidates and 12 generations after initialization (156 objective evaluations). Mean simulated gains in seconds over the centreline follow. Runtime varies by computer.

| Circuit | DE | GA | PSO |
|---|---:|---:|---:|
| Silverstone | 1.198 | 0.990 | 1.217 |
| Monza | 0.475 | 0.524 | 0.688 |
| Albert Park | 0.654 | 0.647 | 1.071 |

Three seeds give a small comparison. The offline replay uses DE with seed 42, matching the dashboard defaults. These gains compare simulated lines using the same model. They do not establish accuracy against real drivers.
