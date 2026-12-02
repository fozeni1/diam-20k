"""Учебный бортовой компьютер и запас электрической энергии."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AvionicsPower:
    battery_initial_wh: float
    processor_power_w: float
    auxiliary_power_w: float

    def __post_init__(self):
        if not (isfinite(self.battery_initial_wh) and self.battery_initial_wh >= 0):
            raise ValueError("Начальный запас батареи должен быть конечным и неотрицательным")
        if not (isfinite(self.processor_power_w) and self.processor_power_w > 0):
            raise ValueError("Мощность процессора должна быть конечной и положительной")
        if not (self.auxiliary_power_w >= 0 and isfinite(self.power_w)):
            raise ValueError("Некорректная суммарная мощность бортовой электроники")

    @property
    def power_w(self):
        return self.auxiliary_power_w + self.processor_power_w

    def required_wh(self, elapsed_s):
        return self.power_w * (float(elapsed_s) / 3600)

    def battery(self, elapsed_s):
        used = min(self.required_wh(elapsed_s), self.battery_initial_wh)
        return {"electric_used_wh": used, "battery_remaining_wh": self.battery_initial_wh - used}


class FlightComputer:
    """Считывает последние измерения в каждом рабочем цикле."""

    def __init__(self, power, rate_hz):
        self.power = power
        self.rate_hz = rate_hz
        self.cycles = 0
        self.gnss_available = False
        self.range_available = False

    def update(self, sensors, elapsed_s):
        if self.power.required_wh(elapsed_s) >= self.power.battery_initial_wh:
            self.gnss_available = False
            self.range_available = False
            return
        self.cycles += 1
        self.gnss_available = (sensors.get("gnss_deg_deg_m") is not None
                               and sensors.get("gnss_velocity_ned_m_s") is not None)
        self.range_available = sensors.get("range_down_m") is not None

    def readout(self, elapsed_s):
        battery = self.power.battery(elapsed_s)
        powered = battery["battery_remaining_wh"] > 0
        return {**battery, "processor_cycles": self.cycles, "powered": powered,
                "gnss_available": powered and self.gnss_available,
                "range_available": powered and self.range_available}

    def summary(self, elapsed_s):
        return {**self.power.battery(elapsed_s), "battery_initial_wh": self.power.battery_initial_wh,
                "electric_power_w": self.power.power_w, "processor_power_w": self.power.processor_power_w,
                "processor_rate_hz": self.rate_hz}
