"""UCI dataset access and chronological partitioning."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Occupancy_Estimation.csv"
ARTIFACT = ROOT / "artifacts" / "model.joblib"
DEPLOYMENT_MODEL = ROOT / "ecosense" / "assets" / "occupancy_model.joblib"
REPORT = ROOT / "results" / "benchmark.json"
TARGET = "Room_Occupancy_Count"
TIMESTAMP = "timestamp"
URL = "https://archive.ics.uci.edu/static/public/864/room+occupancy+estimation.zip"


@dataclass(frozen=True)
class Sensor:
    name: str
    cost: float
    columns: tuple[str, ...]
    unit: str


SENSORS = (
    Sensor("Motion", 1.0, ("S6_PIR", "S7_PIR"), "binary"),
    Sensor("Light", 1.5, tuple(f"S{i}_Light" for i in range(1, 5)), "lx"),
    Sensor("Temperature", 2.0, tuple(f"S{i}_Temp" for i in range(1, 5)), "°C"),
    Sensor("Sound", 3.0, tuple(f"S{i}_Sound" for i in range(1, 5)), "V"),
    Sensor("CO₂", 5.0, ("S5_CO2",), "ppm"),
)
COSTS = tuple(sensor.cost for sensor in SENSORS)
TOTAL_COST = sum(COSTS)
CLASSES = np.arange(4)
FEATURES = tuple(column for sensor in SENSORS for column in sensor.columns)


def load_data(path=DATA):
    if not path.exists():
        with urlopen(URL, timeout=30) as response, ZipFile(BytesIO(response.read())) as archive:
            name = next(name for name in archive.namelist() if name.endswith(".csv"))
            payload = archive.read(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    frame = pd.read_csv(path)
    frame[TIMESTAMP] = pd.to_datetime(frame["Date"] + " " + frame["Time"], format="mixed")
    frame = frame.sort_values(TIMESTAMP, kind="stable").reset_index(drop=True)
    if frame[TIMESTAMP].duplicated().any():
        raise ValueError("Expected one observation per timestamp")
    if not np.isfinite(frame[list(FEATURES)].to_numpy()).all():
        raise ValueError("Expected finite dataset measurements")
    if not frame[TARGET].isin(CLASSES).all():
        raise ValueError("Unexpected occupancy class")
    return frame


def chronological_split(frame):
    # Reserve the January recording session as the untouched temporal holdout.
    times = frame[TIMESTAMP]
    train_end = pd.Timestamp("2017-12-23")
    validation_end = pd.Timestamp("2017-12-23 16:30:00")
    calibration_end = pd.Timestamp("2018-01-10")
    return {
        "train": frame.loc[times < train_end],
        "validation": frame.loc[(times >= train_end) & (times < validation_end)],
        "calibration": frame.loc[(times >= validation_end) & (times < calibration_end)],
        "test": frame.loc[times >= calibration_end],
    }


class RecordedRow:
    """Implements on-demand grouped sensor reads for one recorded row."""

    def __init__(self, row, *, shifted=False):
        self._row = row
        self._shifted = shifted

    def read(self, index):
        values = tuple(float(self._row[column]) for column in SENSORS[index].columns)
        if self._shifted and index == 1:
            return tuple(value * .55 for value in values)
        if self._shifted and index == 4:
            return (values[0] + 150.0,)
        return values
