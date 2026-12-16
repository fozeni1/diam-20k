"""Инерциальное счисление в полёте и послеполётное сравнение с траекторией."""

import numpy as np

from .scenarios import GRAVITY_M_S2


def bmi088_samples(gyro, accel, rng, sample_rate_hz=200.):
    """Модель белого шума и 16-битного преобразования в полосе до частоты Найквиста."""
    def digitize(values, density, limit):
        # Односторонняя эквивалентная полоса идеального фильтра до половины частоты отсчётов.
        noisy = values + rng.normal(0, density * np.sqrt(sample_rate_hz / 2), values.shape)
        step = limit / 32768
        return np.clip(np.rint(noisy / step), -32768, 32767) * step

    return (digitize(gyro, np.deg2rad(0.014), np.deg2rad(250)),
            digitize(accel, 175e-6 * GRAVITY_M_S2, 6 * GRAVITY_M_S2))


def _imu_interval(angle, rotation, left_force, right_force):
    x, y, z = angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.linalg.norm(angle)
    # Через sinc формула Родрига работает и при нулевом угле.
    increment = (np.eye(3) + np.sinc(theta / np.pi) * skew +
                 0.5 * np.sinc(theta / (2*np.pi))**2 * (skew @ skew))
    next_rotation = rotation @ increment
    accel = (rotation @ left_force + next_rotation @ right_force) / 2
    accel[2] += GRAVITY_M_S2
    return next_rotation, accel


def displacement(time, gyro, specific_force, initial_rotation, initial_velocity):
    """Смещение NED по синхронной записи IMU, известной начальной ориентации и скорости."""
    dt_s = np.diff(time)
    angles = dt_s[:, None] * (gyro[1:] + gyro[:-1]) / 2
    rotation = initial_rotation.copy()
    velocity = initial_velocity.copy()
    positions = np.zeros((len(time), 3))
    for i, (angle, dt) in enumerate(zip(angles, dt_s)):
        rotation, accel = _imu_interval(angle, rotation, specific_force[i], specific_force[i+1])
        positions[i+1] = positions[i] + velocity * dt + accel * dt**2 / 2
        velocity = velocity + accel * dt
    return positions


def _finite_array(value, shape):
    array = np.array(value, dtype=float, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Для ИНС нужен массив конечных чисел формы {shape}")
    return array


class LiveINS:
    """Текущая оценка NED по IMU с коррекцией по свежим отметкам GNSS."""

    def __init__(self, initial_position, initial_rotation, initial_velocity):
        self._position = _finite_array(initial_position, (3,))
        self._rotation = _finite_array(initial_rotation, (3, 3))
        self._velocity = _finite_array(initial_velocity, (3,))
        self._time = self._last_fix = None
        self._gyro = self._force = None

    def update(self, time_s, gyro, specific_force, *, gnss_position=None, gnss_velocity=None):
        """Принять очередную пару IMU и, при наличии, синхронную отметку GNSS.

        Первая пара задаёт время начального состояния. Координаты и скорость
        GNSS передаются вместе, только в момент выдачи новой отметки.
        """
        time_s = float(time_s)
        if not np.isfinite(time_s) or (self._time is not None and time_s <= self._time):
            raise ValueError("Время отсчётов ИНС должно быть конечным и строго возрастать")
        gyro = _finite_array(gyro, (3,))
        specific_force = _finite_array(specific_force, (3,))
        if (gnss_position is None) != (gnss_velocity is None):
            raise ValueError("Отметка GNSS должна содержать положение и скорость")
        if gnss_position is not None:
            gnss_position = _finite_array(gnss_position, (3,))
            gnss_velocity = _finite_array(gnss_velocity, (3,))

        if self._time is not None:
            dt = time_s - self._time
            angle = dt * (self._gyro + gyro) / 2
            self._rotation, accel = _imu_interval(angle, self._rotation, self._force, specific_force)
            self._position = self._position + self._velocity * dt + accel * dt**2 / 2
            self._velocity = self._velocity + accel * dt
        if gnss_position is not None:
            self._position = gnss_position
            self._velocity = gnss_velocity
            self._last_fix = time_s
        self._time, self._gyro, self._force = time_s, gyro, specific_force
        return {
            "ins_position_ned_m": self._position.tolist(),
            "ins_velocity_ned_m_s": self._velocity.tolist(),
            "ins_fix_age_s": None if self._last_fix is None else time_s - self._last_fix,
        }


def causal_replay(samples, series, origin):
    """Заполнить кадры оценкой ИНС по измерениям, доступным к их времени."""
    first = samples[0]
    ins = LiveINS(first["ned"], first["attitude"], first["velocity"])
    frames = {row["time"]: row for row in samples}
    fixes = dict(series["gnss_deg_deg_m"])
    velocities = dict(series["gnss_velocity_ned_m_s"])
    for (time_s, gyro), (accel_time, force) in zip(
        series["gyro_rad_s"], series["accel_m_s2"], strict=True
    ):
        if time_s != accel_time:
            raise ValueError("Отсчёты гироскопа и акселерометра должны быть синхронизированы")
        geo, velocity = fixes.get(time_s), velocities.get(time_s)
        if geo is not None and velocity is not None:
            state = ins.update(time_s, gyro, force, gnss_position=origin.to_ned(*geo),
                               gnss_velocity=velocity)
        else:
            state = ins.update(time_s, gyro, force)
        row = frames.get(time_s)
        if row is not None:
            row.update(state)
            row["ins_online_error_m"] = float(np.linalg.norm(
                np.asarray(state["ins_position_ned_m"]) - row["ned"]
            ))
    if any("ins_online_error_m" not in row for row in samples):
        raise ValueError("Кадры и отсчёты ИНС должны быть синхронизированы")
    return {
        "ins_online_max_error_m": max(row["ins_online_error_m"] for row in samples),
        "ins_online_final_error_m": samples[-1]["ins_online_error_m"],
    }


def reconstruct_recording(time, offsets, fix_times, fix_positions):
    """Привязка записанной IMU к двум соседним отметкам GNSS, с обеих сторон пропуска."""
    corrected = np.full_like(offsets, np.nan, dtype=float)
    if not len(fix_times):
        return corrected
    indices = np.searchsorted(time, fix_times)
    residual = np.asarray(fix_positions) - offsets[indices]
    # Для интерполяции нужна отметка с каждой стороны. Края записи оставляем пустыми.
    inside = (time >= fix_times[0]) & (time <= fix_times[-1])
    correction = np.column_stack([np.interp(time[inside], fix_times, axis) for axis in residual.T])
    corrected[inside] = offsets[inside] + correction
    return corrected


def audit_replay(samples, series, origin):
    """Сравнивает смещение по IMU с траекторией от старта и от последней отметки GNSS."""
    def values(channel):
        return np.array([v for _, v in series[channel]])

    t = np.array([t for t, _ in series["gyro_rad_s"]])
    rate = 1 / (t[1] - t[0]) if len(t) > 1 else 200.
    gyro, accel = bmi088_samples(values("gyro_rad_s"), values("accel_m_s2"), np.random.default_rng(42), rate)
    first = samples[0]
    offsets = displacement(t, gyro, accel, np.array(first["attitude"]), np.array(first["velocity"]))
    for name, measured in (("gyro_rad_s", gyro), ("accel_m_s2", accel)):
        series[name] = [[float(stamp), value] for stamp, value in zip(t, measured.tolist())]

    fixes = [(stamp, origin.to_ned(*geo)) for stamp, geo in series["gnss_deg_deg_m"] if geo is not None]
    reconstructed = reconstruct_recording(t, offsets, [f[0] for f in fixes], [f[1] for f in fixes])
    reconstruction_errors = []
    fix_index = -1
    max_relative_error = None
    for row in samples:
        i = np.searchsorted(t, row["time"])
        row["sensors"]["gyro_rad_s"] = series["gyro_rad_s"][i][1]
        row["sensors"]["accel_m_s2"] = series["accel_m_s2"][i][1]
        row["ins_displacement_ned_m"] = offsets[i].tolist()
        row["reconstructed_ned_m"] = row["reconstruction_error_m"] = None
        if np.isfinite(reconstructed[i]).all():
            row["reconstructed_ned_m"] = reconstructed[i].tolist()
            error = float(np.linalg.norm(reconstructed[i] - row["ned"]))
            row["reconstruction_error_m"] = error
            reconstruction_errors.append(error)
        row["ins_error_m"] = float(np.linalg.norm(offsets[i] + first["ned"] - row["ned"]))
        while fix_index+1 < len(fixes) and fixes[fix_index+1][0] <= row["time"]:
            fix_index += 1
            fix_time, fix_ned = fixes[fix_index]
            fix_offset = offsets[np.searchsorted(t, fix_time)]
        row["fix_age_s"] = row["ins_increment_error_m"] = None
        if fix_index >= 0:
            row["fix_age_s"] = row["time"] - fix_time
            error = np.linalg.norm((offsets[i] - fix_offset) - (row["ned"] - np.asarray(fix_ned)))
            row["ins_increment_error_m"] = float(error)
            max_relative_error = max(float(error), max_relative_error or 0.)
    return {"ins_final_error_m": samples[-1]["ins_error_m"],
            "ins_increment_max_m": max_relative_error,
            "reconstruction_max_m": max(reconstruction_errors, default=None),
            "reconstruction_frames": len(reconstruction_errors),
            "gnss_received": len(fixes), "gnss_expected": len(series["gnss_deg_deg_m"])}
