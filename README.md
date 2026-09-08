# Racing Line Optimizer — Phase 3 Motorsport Studio

A professional-grade physics simulator, racing line optimizer, aerodynamic downforce mapper, and race engineer web studio.

---

## What's New in Phase 3 ("Crazy Good")

1. **Streamlit Race Engineer Studio (`app.py`)**:

   - Web application running live at `http://localhost:8501`.
   - Circuit selector + custom CSV uploader.
   - Vehicle garage & aerodynamic tuning sliders (Mass, Power, Aero Downforce $C_L\cdot A$, Mechanical Grip, DRS).
   - Real-time optimization progress bar.
   - Interactive circuit velocity map and tire G-G diagram.
   - Head-to-head multi-car arena with F1 broadcast delta time telemetry ($\Delta t$).
   - Real-time animated lap replayer with timeline scrubber.
   - Multi-lap race stint tire degradation simulator.
2. **Speed-Dependent Aero Downforce ($v^2$) & DRS Physics**:

   - Aero downforce dynamically boosts tire cornering grip at speed:
     $$
     F_{\text{downforce}} = \frac{1}{2} \rho C_{LA} v^2 \implies a_{\text{lat,max}}(v) = \mu \left(g + \frac{F_{\text{downforce}}}{m}\right)
     $$
   - Drag deceleration scales with $v^2$.
   - **DRS (Drag Reduction System)**: Automatically cuts drag on straights to increase top speed.
3. **Multi-Objective Strategy: Qualifying vs. Race Line**:

   - `qualifying`: 100% time attack (sharp late apexes, maximum $G$).
   - `race_tire_saving`: Multi-objective optimization balancing lap time against tire stress:
     $$
     \text{Cost} = \text{Lap Time} + \alpha_{\text{tire}} \cdot (\text{Tire Energy})
     $$
4. **F1 Broadcast $\Delta t$ Telemetry & Discrete Braking Zones**:

   - Continuous time delta trace: $\Delta t(s) = t_{\text{target}}(s) - t_{\text{ref}}(s)$.
   - Automated detection of heavy braking zones and braking distance meters.
5. **Animated Ghost Car Replay (`racing/animation.py`)**:

   - Play/Pause controls and speed scrubber slider showing dynamic position, velocity, and driving phase.

---

## Quickstart

### Launch Web Studio UI

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser!

### CLI Commands

```bash
# 1. Optimize on Real Monza with Aero Downforce & Friction Circle
python main.py --track monza_real --vehicle f1 --friction-circle --stint 10 --save-plots --interactive

# 2. Multi-Car Comparison at Spa-Francorchamps
python main.py --track spa_real --compare gt3 f1 lmp1 --quick --save-plots --interactive

# 3. Technical Karting
python main.py --track kart_track --vehicle kart --quick --save-plots
```

---

## Test Suite

```bash
python -m pytest tests/ -v
```

**27 unit tests pass** covering kinematics, aerodynamics ($v^2$), delta telemetry, friction circle, stint simulation, and circuit schemas.
