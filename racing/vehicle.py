from dataclasses import dataclass
from typing import Dict, Callable


@dataclass
class Vehicle:
    name: str
    mass: float  # kg
    max_accel: float  # m/s^2 — baseline low-speed longitudinal traction limit
    max_brake: float  # m/s^2 — baseline longitudinal braking limit (positive)
    max_lateral: float  # m/s^2 — baseline mechanical cornering grip limit
    max_speed: float  # m/s — top speed clamp
    tire_wear_factor: float = 1.0  # relative tire degradation coefficient
    fuel_burn_rate: float = 0.002  # kg of fuel burned per meter at full throttle
    c_la: float = 0.0  # Downforce coeff C_L * Area (m^2)
    c_d: float = 0.35  # Drag coeff C_D * Area (m^2)
    drs_bonus: float = (
        0.0  # Drag reduction factor when DRS open (e.g. 0.25 = 25% less drag)
    )

    load_exponent: float = 1.0
    power_w: float = float("inf")

    @property
    def mu_mechanical(self) -> float:
        """Baseline mechanical tire coefficient of friction (grip / g)."""
        return self.max_lateral / 9.81

    def lateral_accel_at_speed(self, v: float) -> float:
        """
        Calculate aerodynamic speed-dependent lateral grip limit:
        Grip scales sublinearly with normal load for load-sensitive tyres.
        F_aero = 0.5 * rho * C_LA * v^2   (rho = 1.225 kg/m^3)
        """
        if self.c_la <= 0.0:
            return self.max_lateral
        rho = 1.225
        downforce = 0.5 * rho * self.c_la * (v**2)
        effective_g = 9.81 * (1 + downforce / (9.81 * self.mass)) ** self.load_exponent
        return self.mu_mechanical * effective_g

    def aero_drag_decel(self, v: float, drs_active: bool = False) -> float:
        """Aero drag deceleration at speed v (m/s^2)."""
        rho = 1.225
        eff_cd = self.c_d * (1.0 - self.drs_bonus) if drs_active else self.c_d
        drag_force = 0.5 * rho * eff_cd * (v**2)
        return drag_force / self.mass

    @classmethod
    def kart(cls) -> "Vehicle":
        return cls(
            name="Go-Kart",
            mass=160.0,
            max_accel=5.5,
            max_brake=11.0,
            max_lateral=16.0,
            max_speed=32.0,  # ~115 km/h
            tire_wear_factor=0.7,
            fuel_burn_rate=0.0005,
            c_la=0.0,
            c_d=0.45,
            drs_bonus=0.0,
        )

    @classmethod
    def street_car(cls) -> "Vehicle":
        return cls(
            name="Street Car",
            mass=1500.0,
            max_accel=4.0,
            max_brake=10.0,
            max_lateral=9.0,
            max_speed=70.0,  # 252 km/h
            tire_wear_factor=0.6,
            fuel_burn_rate=0.0015,
            c_la=0.15,
            c_d=0.75,
            drs_bonus=0.0,
        )

    @classmethod
    def formula_ford(cls) -> "Vehicle":
        return cls(
            name="Formula Ford",
            mass=450.0,
            max_accel=7.0,
            max_brake=14.0,
            max_lateral=15.0,
            max_speed=65.0,  # 234 km/h
            tire_wear_factor=0.8,
            fuel_burn_rate=0.0009,
            c_la=0.3,
            c_d=0.65,
            drs_bonus=0.0,
        )

    @classmethod
    def gt4(cls) -> "Vehicle":
        return cls(
            name="GT4",
            mass=1420.0,
            max_accel=5.0,
            max_brake=11.0,
            max_lateral=12.0,
            max_speed=75.0,  # 270 km/h
            tire_wear_factor=0.9,
            fuel_burn_rate=0.0018,
            c_la=0.8,
            c_d=0.85,
            drs_bonus=0.0,
        )

    @classmethod
    def gt3(cls) -> "Vehicle":
        return cls(
            name="GT3",
            mass=1280.0,
            max_accel=6.5,
            max_brake=13.0,
            max_lateral=15.0,
            max_speed=82.0,  # ~295 km/h
            tire_wear_factor=1.0,
            fuel_burn_rate=0.0022,
            c_la=2.5,
            c_d=0.95,
            drs_bonus=0.0,
        )

    @classmethod
    def lmp1(cls) -> "Vehicle":
        return cls(
            name="LMP1 Hypercar",
            mass=930.0,
            max_accel=11.0,
            max_brake=25.0,
            max_lateral=22.0,
            max_speed=95.0,  # ~342 km/h
            tire_wear_factor=1.4,
            fuel_burn_rate=0.0028,
            c_la=4.2,
            c_d=0.92,
            drs_bonus=0.15,
        )

    @classmethod
    def f1(cls):
        from dataclasses import replace
        import json
        from pathlib import Path

        params = json.loads(Path(__file__).with_name("fit.json").read_text())[
            "parameters"
        ]
        return replace(cls.uncalibrated_f1(), **params)

    @classmethod
    def uncalibrated_f1(cls) -> "Vehicle":
        return cls(
            name="F1",
            mass=798.0,
            max_accel=15.0,
            max_brake=42.0,
            max_lateral=16.2,
            load_exponent=0.72,
            power_w=740000.0,
            max_speed=98.0,  # ~353 km/h
            tire_wear_factor=1.8,
            fuel_burn_rate=0.00055,
            c_la=5.6,
            c_d=1.10,
            drs_bonus=0.30,
        )

    @classmethod
    def ev_hypercar(cls) -> "Vehicle":
        return cls(
            name="EV Hypercar",
            mass=1950.0,
            max_accel=13.0,
            max_brake=14.0,
            max_lateral=13.5,
            max_speed=96.0,  # ~345 km/h
            tire_wear_factor=1.5,
            fuel_burn_rate=0.0,
            c_la=1.8,
            c_d=0.72,
            drs_bonus=0.10,
        )

    def __str__(self) -> str:
        aero_str = f" | Downforce C_LA: {self.c_la:.1f} m^2" if self.c_la > 0 else ""
        return (
            f"{self.name}\n"
            f"  Mass: {self.mass:.0f} kg\n"
            f"  Accel: {self.max_accel:.1f} m/s^2  |  Brake: {self.max_brake:.1f} m/s^2  |  Lateral: {self.max_lateral:.1f} m/s^2{aero_str}\n"
            f"  Top speed: {self.max_speed * 3.6:.1f} km/h"
        )


VEHICLE_PRESETS: Dict[str, Callable[[], Vehicle]] = {
    "kart": Vehicle.kart,
    "street_car": Vehicle.street_car,
    "formula_ford": Vehicle.formula_ford,
    "gt4": Vehicle.gt4,
    "gt3": Vehicle.gt3,
    "lmp1": Vehicle.lmp1,
    "f1": Vehicle.f1,
    "ev_hypercar": Vehicle.ev_hypercar,
}


def get_vehicle(name: str) -> Vehicle:
    """Get a vehicle by preset name. Raises KeyError if not found."""
    clean_name = name.lower().strip()
    if clean_name not in VEHICLE_PRESETS:
        available = ", ".join(VEHICLE_PRESETS.keys())
        raise KeyError(f"Unknown vehicle preset '{name}'. Available: {available}")
    return VEHICLE_PRESETS[clean_name]()
