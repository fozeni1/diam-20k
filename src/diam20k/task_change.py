"""Изменения задания на маршевом участке учебного полёта."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Maneuver:
    start_s: float
    duration_s: float
    east_m: float
    up_m: float

    @property
    def end_s(self):
        return self.start_s + self.duration_s

    def validate(self, earliest_s, latest_s):
        if not all(isinstance(v, (int, float)) and isfinite(v) for v in vars(self).values()):
            raise ValueError("Параметры манёвра должны быть конечными числами")
        if not 20 <= self.duration_s <= 90:
            raise ValueError("Длительность от 20 до 90 с")
        if abs(self.east_m) > 80 or not 0 <= self.up_m <= 40 or not (self.east_m or self.up_m):
            raise ValueError("Задайте смещение до ±80 м или подъём до 40 м")
        if self.start_s < earliest_s or self.end_s > latest_s:
            raise ValueError("Выберите свободный интервал маршевого полёта до начала торможения")

    def derivatives(self, time_s):
        """Первая и вторая производные плавного ухода и возврата."""
        u = (time_s - self.start_s) / self.duration_s
        if not 0 < u < 1:
            return 0., 0.
        # 64 u³(1−u)³ равно 1 в середине, на стыках нулевые скорость и ускорение.
        v = 192 * u**2 * (1-u)**2 * (1-2*u) / self.duration_s
        a = 384 * u * (1-u) * (1-5*u+5*u*u) / self.duration_s**2
        return v, a
