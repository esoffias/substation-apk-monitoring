from __future__ import annotations

import html
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest

from config import (
    CURRENT_CRITICAL_A,
    DB_PATH,
    FACILITIES,
    PARAMETERS,
    TEMPERATURE_CRITICAL_C,
    VOLTAGE_HIGH_V,
    VOLTAGE_LOW_V,
)


# =============================================================================
# ФИЗИЧЕСКАЯ МОДЕЛЬ ПОДСТАНЦИИ (ДЕМО-КАЛИБРОВКА)
# =============================================================================

LINE_NO_LOAD_VOLTAGE_V = 386.0     # Напряжение холостого хода, В
LINE_IMPEDANCE_OHM = 0.4           # Эквивалентное сопротивление линии, Ом
BASE_THERMAL_TEMP_C = 46.0         # Базовая температура (среда + потери ХХ), °C
JOULE_HEATING_COEFF = 0.062        # Коэффициент нагрева Джоуля–Ленца, °C/А²
THERMAL_INERTIA_ALPHA = 0.45       # Скорость теплового отклика (0..1)
TELEMETRY_MODEL_VERSION = "physics_v2"

ML_FEATURE_COLUMNS = [
    "Ток",
    "Напряжение",
    "Температура",
    "Мощность_кВА",
    "Невязка_T",
    "Лямбда_I",
    "Лямбда_T",
]


def expected_voltage_v(current_a: float | pd.Series | np.ndarray) -> float | pd.Series | np.ndarray:
    """Ожидаемое напряжение сети по закону Ома: U = U_xx - I * R."""
    return LINE_NO_LOAD_VOLTAGE_V - current_a * LINE_IMPEDANCE_OHM


def expected_temperature_c(current_a: float | pd.Series | np.ndarray) -> float | pd.Series | np.ndarray:
    """Установившаяся температура по закону Джоуля–Ленца: T = T_баз + k * I^2."""
    return BASE_THERMAL_TEMP_C + JOULE_HEATING_COEFF * (current_a ** 2)


def apparent_power_kva(
    current_a: float | pd.Series | np.ndarray,
    voltage_v: float | pd.Series | np.ndarray,
) -> float | pd.Series | np.ndarray:
    """Полная трёхфазная мощность, кВА: S = sqrt(3) * U * I / 1000."""
    return np.sqrt(3.0) * voltage_v * current_a / 1000.0


def build_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Строит матрицу физических и динамических (lambda) признаков для ИИ."""
    work = df[["Ток", "Напряжение", "Температура"]].astype(float).copy()

    prev_i_ewm = work["Ток"].ewm(alpha=0.35, adjust=False).mean().shift(1).fillna(work["Ток"])
    prev_t_ewm = work["Температура"].ewm(alpha=0.35, adjust=False).mean().shift(1).fillna(work["Температура"])

    features = pd.DataFrame(index=work.index)
    features["Ток"] = work["Ток"]
    features["Напряжение"] = work["Напряжение"]
    features["Температура"] = work["Температура"]
    features["Мощность_кВА"] = apparent_power_kva(work["Ток"], work["Напряжение"])
    features["Невязка_T"] = work["Температура"] - expected_temperature_c(work["Ток"])
    features["Лямбда_I"] = work["Ток"] - prev_i_ewm
    features["Лямбда_T"] = work["Температура"] - prev_t_ewm
    return features[ML_FEATURE_COLUMNS]


def compute_latest_physics(df: pd.DataFrame) -> dict[str, float]:
    """Возвращает физические показатели и оценки лямбд для последней точки ряда."""
    features = build_ml_features(df)
    last_row = features.iloc[-1]
    i_val = float(last_row["Ток"])
    u_val = float(last_row["Напряжение"])
    t_val = float(last_row["Температура"])
    t_exp = float(expected_temperature_c(i_val))
    u_exp = float(expected_voltage_v(i_val))
    return {
        "power_kva": float(last_row["Мощность_кВА"]),
        "t_expected": t_exp,
        "u_expected": u_exp,
        "thermal_residual": t_val - t_exp,
        "voltage_residual": u_val - u_exp,
        "lambda_i": float(last_row["Лямбда_I"]),
        "lambda_t": float(last_row["Лямбда_T"]),
    }


def _generate_physical_series(
    length: int,
    rng: np.random.Generator,
    phase: float,
    step_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Генерирует согласованные по физике ряды I, U, T."""
    hours = np.arange(length, dtype=float) * step_hours
    daily_wave = 2.4 * np.sin(2.0 * np.pi * hours / 24.0 - np.pi / 2.0 + phase)

    current = np.empty(length, dtype=float)
    current[0] = 15.0 + daily_wave[0] + rng.normal(0.0, 0.8)
    for k in range(1, length):
        target_i = 15.0 + daily_wave[k]
        current[k] = current[k - 1] + 0.45 * (target_i - current[k - 1]) + rng.normal(0.0, 0.9)
    current = np.clip(current, 4.0, None)

    voltage = expected_voltage_v(current) + rng.normal(0.0, 2.2, size=length)

    ambient = 22.0 + 3.5 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0)
    temperature = np.empty(length, dtype=float)
    temperature[0] = ambient[0] + 24.0 + JOULE_HEATING_COEFF * (current[0] ** 2)
    for k in range(1, length):
        t_eq = ambient[k] + 24.0 + JOULE_HEATING_COEFF * (current[k] ** 2)
        temperature[k] = (
            temperature[k - 1]
            + THERMAL_INERTIA_ALPHA * (t_eq - temperature[k - 1])
            + rng.normal(0.0, 0.8)
        )
    temperature = np.clip(temperature, 15.0, None)
    return current, voltage, temperature


# =============================================================================
# SQLITE: ИСТОРИЯ ТЕЛЕМЕТРИИ, СОБЫТИЙ, РЕМОНТОВ И ОБОРУДОВАНИЯ
# =============================================================================

def db_connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def db_session():
    connection = db_connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def timestamp_text(value: datetime | pd.Timestamp | date) -> str:
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, datetime.max.time().replace(microsecond=0))
    return value.isoformat(timespec="seconds")


def initialize_database() -> None:
    """Создает локальную БД, заполняет год согласованных данных и архивирует старое."""
    with db_session() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS db_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS telemetry (
                facility TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                current_a REAL NOT NULL,
                voltage_v REAL NOT NULL,
                temperature_c REAL NOT NULL,
                PRIMARY KEY (facility, timestamp)
            );
            CREATE INDEX IF NOT EXISTS idx_telemetry_time
                ON telemetry (facility, timestamp);

            CREATE TABLE IF NOT EXISTS telemetry_archive (
                facility TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                current_a REAL NOT NULL,
                voltage_v REAL NOT NULL,
                temperature_c REAL NOT NULL,
                PRIMARY KEY (facility, timestamp)
            );
            CREATE INDEX IF NOT EXISTS idx_telemetry_archive_time
                ON telemetry_archive (facility, timestamp);

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                facility TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                parameter TEXT NOT NULL,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS repairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                facility TEXT NOT NULL,
                repair_date TEXT NOT NULL,
                equipment_name TEXT NOT NULL,
                reason TEXT NOT NULL,
                work_done TEXT NOT NULL,
                engineer TEXT NOT NULL,
                result TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS equipment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                facility TEXT NOT NULL,
                equipment_name TEXT NOT NULL,
                manufacturer TEXT NOT NULL,
                model TEXT NOT NULL,
                serial_number TEXT NOT NULL,
                install_date TEXT NOT NULL,
                service_life_years INTEGER NOT NULL,
                manufacturer_contact TEXT NOT NULL,
                notes TEXT NOT NULL
            );
            """
        )

        # Оставляем только ферму «Рассвет».
        for table in ("telemetry", "telemetry_archive", "events", "repairs", "equipment"):
            connection.execute(
                f"DELETE FROM {table} WHERE facility != ?",
                (FACILITIES[0],),
            )

        meta_row = connection.execute(
            "SELECT value FROM db_meta WHERE key = 'telemetry_model_version'"
        ).fetchone()
        current_version = meta_row[0] if meta_row else None
        total_rows = connection.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]

        # Если БД пустая или от старой (нефизичной) версии — пересоздаём только телеметрию.
        if total_rows == 0 or current_version != TELEMETRY_MODEL_VERSION:
            connection.execute("DELETE FROM telemetry")
            connection.execute("DELETE FROM telemetry_archive")

            now_hour = pd.Timestamp.now().floor("h")
            date_index = pd.date_range(end=now_hour, periods=365 * 24, freq="h")
            seed_events: list[tuple[str, str, str, str, str, str]] = []

            for facility_index, facility in enumerate(FACILITIES):
                rng = np.random.default_rng(20261125 + facility_index * 173)
                current, voltage, temperature = _generate_physical_series(
                    length=len(date_index),
                    rng=rng,
                    phase=facility_index * 0.7,
                    step_hours=1.0,
                )

                # Три учебных диагностических эпизода в истории:
                # 1) локальный перегрев при нормальном токе (поймает тепловая невязка и лямбда T)
                # 2) резкий скачок нагрузки + просадка напряжения + нагрев
                # 3) просадка напряжения сети
                episode_specs = [
                    (1150 + facility_index * 37, 5, 1.5, 22.0, -3.0),
                    (3900 + facility_index * 29, 4, 24.0, 32.0, -14.0),
                    (6900 - facility_index * 23, 6, 4.0, 8.0, -22.0),
                ]
                for start, length_ep, current_add, temp_add, voltage_add in episode_specs:
                    end = min(start + length_ep, len(date_index))
                    current[start:end] += current_add
                    temperature[start:end] += temp_add
                    voltage[start:end] += voltage_add

                rows = [
                    (
                        facility,
                        timestamp.to_pydatetime().isoformat(timespec="seconds"),
                        float(max(0.0, current_value)),
                        float(voltage_value),
                        float(max(0.0, temperature_value)),
                    )
                    for timestamp, current_value, voltage_value, temperature_value in zip(
                        date_index, current, voltage, temperature
                    )
                ]
                connection.executemany(
                    """INSERT OR IGNORE INTO telemetry
                       (facility, timestamp, current_a, voltage_v, temperature_c)
                       VALUES (?, ?, ?, ?, ?)""",
                    rows,
                )

                if total_rows == 0:
                    for offset, parameter, description in [
                        (1150 + facility_index * 37, "Температура", "Учебный эпизод локального перегрева при штатном токе."),
                        (3900 + facility_index * 29, "Ток", "Учебный эпизод перегрузки и скачка температуры."),
                        (6900 - facility_index * 23, "Напряжение", "Учебный эпизод просадки напряжения сети."),
                    ]:
                        event_time = date_index[min(offset, len(date_index) - 1)].to_pydatetime()
                        seed_events.append(
                            (
                                facility,
                                event_time.isoformat(timespec="seconds"),
                                "Историческое отклонение (симуляция)",
                                "Предупреждение",
                                parameter,
                                description,
                            )
                        )

            if seed_events:
                connection.executemany(
                    """INSERT INTO events
                       (facility, timestamp, event_type, severity, parameter, description)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    seed_events,
                )

            connection.execute(
                """INSERT OR REPLACE INTO db_meta (key, value)
                   VALUES ('telemetry_model_version', ?)""",
                (TELEMETRY_MODEL_VERSION,),
            )

        # В оперативной таблице остаются последние 365 дней; старые записи переносятся в архив.
        cutoff = timestamp_text(datetime.now() - timedelta(days=365))
        connection.execute(
            """INSERT OR IGNORE INTO telemetry_archive
               (facility, timestamp, current_a, voltage_v, temperature_c)
               SELECT facility, timestamp, current_a, voltage_v, temperature_c
               FROM telemetry WHERE timestamp < ?""",
            (cutoff,),
        )
        connection.execute("DELETE FROM telemetry WHERE timestamp < ?", (cutoff,))


def add_event(
    facility: str,
    event_type: str,
    severity: str,
    parameter: str,
    description: str,
) -> None:
    with db_session() as connection:
        connection.execute(
            """INSERT INTO events
               (facility, timestamp, event_type, severity, parameter, description)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (facility, timestamp_text(datetime.now()), event_type, severity, parameter, description),
        )


def append_measurement(facility: str, row: pd.Series) -> None:
    with db_session() as connection:
        connection.execute(
            """INSERT OR REPLACE INTO telemetry
               (facility, timestamp, current_a, voltage_v, temperature_c)
               VALUES (?, ?, ?, ?, ?)""",
            (
                facility,
                timestamp_text(pd.Timestamp(row["Время"])),
                float(row["Ток"]),
                float(row["Напряжение"]),
                float(row["Температура"]),
            ),
        )


def read_telemetry(
    facility: str,
    start: datetime,
    end: datetime,
    include_long_archive: bool = False,
) -> pd.DataFrame:
    start_text = timestamp_text(start)
    end_text = timestamp_text(end)
    source = "telemetry"
    if include_long_archive:
        source = """(
            SELECT facility, timestamp, current_a, voltage_v, temperature_c FROM telemetry
            UNION ALL
            SELECT facility, timestamp, current_a, voltage_v, temperature_c FROM telemetry_archive
        )"""
    query = f"""SELECT timestamp, current_a, voltage_v, temperature_c
                FROM {source}
                WHERE facility = ? AND timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp"""
    with db_session() as connection:
        rows = connection.execute(query, (facility, start_text, end_text)).fetchall()
    if not rows:
        return pd.DataFrame(columns=["Время", "Ток", "Напряжение", "Температура"])
    data = pd.DataFrame([dict(row) for row in rows])
    data = data.rename(
        columns={
            "timestamp": "Время",
            "current_a": "Ток",
            "voltage_v": "Напряжение",
            "temperature_c": "Температура",
        }
    )
    data["Время"] = pd.to_datetime(data["Время"])
    return data


def read_events(facility: str | None = None, limit: int = 500) -> pd.DataFrame:
    query = "SELECT timestamp, facility, event_type, severity, parameter, description FROM events"
    params: list[Any] = []
    if facility:
        query += " WHERE facility = ?"
        params.append(facility)
    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(int(limit))
    with db_session() as connection:
        rows = connection.execute(query, params).fetchall()
    if not rows:
        return pd.DataFrame(columns=["Дата и время", "Объект", "Событие", "Уровень", "Параметр", "Описание"])
    frame = pd.DataFrame([dict(row) for row in rows])
    return frame.rename(
        columns={
            "timestamp": "Дата и время",
            "facility": "Объект",
            "event_type": "Событие",
            "severity": "Уровень",
            "parameter": "Параметр",
            "description": "Описание",
        }
    )


def read_repairs(facility: str | None = None) -> pd.DataFrame:
    query = """SELECT repair_date AS 'Дата ремонта', facility AS 'Объект',
               equipment_name AS 'Оборудование', reason AS 'Причина',
               work_done AS 'Выполненные работы', engineer AS 'Ответственный инженер',
               result AS 'Результат' FROM repairs"""
    params: list[Any] = []
    if facility:
        query += " WHERE facility = ?"
        params.append(facility)
    query += " ORDER BY repair_date DESC"
    with db_session() as connection:
        return pd.read_sql_query(query, connection, params=params)


def insert_repair(
    facility: str,
    repair_date: date,
    equipment_name: str,
    reason: str,
    work_done: str,
    engineer: str,
    result: str,
) -> None:
    with db_session() as connection:
        connection.execute(
            """INSERT INTO repairs
               (facility, repair_date, equipment_name, reason, work_done, engineer, result)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (facility, repair_date.isoformat(), equipment_name, reason, work_done, engineer, result),
        )


def read_equipment(facility: str | None = None) -> pd.DataFrame:
    query = """SELECT id AS 'ID', facility AS 'Объект', equipment_name AS 'Оборудование',
               manufacturer AS 'Производитель', model AS 'Модель',
               serial_number AS 'Заводской номер', install_date AS 'Дата установки',
               service_life_years AS 'Срок эксплуатации, лет',
               manufacturer_contact AS 'Контакты производителя', notes AS 'Примечание'
               FROM equipment"""
    params: list[Any] = []
    if facility:
        query += " WHERE facility = ?"
        params.append(facility)
    query += " ORDER BY id DESC"
    with db_session() as connection:
        return pd.read_sql_query(query, connection, params=params)


def insert_equipment(
    facility: str,
    equipment_name: str,
    manufacturer: str,
    model: str,
    serial_number: str,
    install_date: date,
    service_life_years: int,
    manufacturer_contact: str,
    notes: str,
) -> None:
    with db_session() as connection:
        connection.execute(
            """INSERT INTO equipment
               (facility, equipment_name, manufacturer, model, serial_number,
                install_date, service_life_years, manufacturer_contact, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                facility,
                equipment_name,
                manufacturer,
                model,
                serial_number,
                install_date.isoformat(),
                int(service_life_years),
                manufacturer_contact,
                notes,
            ),
        )


# =============================================================================
# ДАННЫЕ МОНИТОРИНГА И МОДЕЛЬ ИИ (ОБУЧЕНИЕ НА БД + ДИНАМИКА)
# =============================================================================

def create_monitoring_data(emergency: bool, seed: int) -> pd.DataFrame:
    """Создает 100 учебных точек телеметрии с минутным шагом и реальной физикой."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("s"), periods=100, freq="min")

    current, voltage, temperature = _generate_physical_series(
        length=100,
        rng=rng,
        phase=0.0,
        step_hours=1.0 / 60.0,
    )

    if emergency:
        # Аварийный разгон тока на последних 10 точках, просадка напряжения и инерционный разогрев
        current[-10:] = rng.normal(loc=45.0, scale=3.5, size=10)
        voltage[-10:] = expected_voltage_v(current[-10:]) + rng.normal(0.0, 2.5, size=10)
        for idx in range(90, 100):
            t_target = float(expected_temperature_c(current[idx]))
            temperature[idx] = temperature[idx - 1] + 0.35 * (t_target - temperature[idx - 1]) + rng.normal(0.0, 1.5)

    return pd.DataFrame(
        {
            "Время": timestamps,
            "Ток": np.clip(current, 0.0, None),
            "Напряжение": voltage,
            "Температура": np.clip(temperature, 0.0, None),
        }
    )


def _load_training_telemetry(facility: str) -> pd.DataFrame:
    with db_session() as connection:
        rows = connection.execute(
            """SELECT timestamp, current_a, voltage_v, temperature_c
               FROM telemetry
               WHERE facility = ?
               ORDER BY timestamp DESC
               LIMIT 8760""",
            (facility,),
        ).fetchall()

    if not rows:
        return create_monitoring_data(emergency=False, seed=42)

    df = pd.DataFrame([dict(row) for row in reversed(rows)])
    df = df.rename(
        columns={
            "timestamp": "Время",
            "current_a": "Ток",
            "voltage_v": "Напряжение",
            "temperature_c": "Температура",
        }
    )
    return df


def train_anomaly_model(facility: str = FACILITIES[0], seed: int = 42) -> IsolationForest:
    """Обучает IsolationForest на истории из БД с физическими и lambda-признаками."""
    history_df = _load_training_telemetry(facility)
    features = build_ml_features(history_df)
    model = IsolationForest(n_estimators=180, contamination=0.02, random_state=seed)
    model.fit(features)
    return model


@st.cache_resource(show_spinner=False)
def get_ai_model(facility: str = FACILITIES[0]) -> IsolationForest:
    return train_anomaly_model(facility=facility)


def classify_last_point(data: pd.DataFrame, facility: str = FACILITIES[0]) -> tuple[str, float]:
    model = get_ai_model(facility)
    features = build_ml_features(data).tail(1)
    prediction = int(model.predict(features)[0])
    score = float(model.decision_function(features)[0])
    return ("аномалия" if prediction == -1 else "норма", score)


def classify_simulator_point(
    current_a: float,
    voltage_v: float,
    temperature_c: float,
    facility: str = FACILITIES[0],
) -> tuple[int, float, dict[str, float]]:
    """Оценивает одиночную точку из симулятора с расчетом физических невязок."""
    model = get_ai_model(facility)
    sample = pd.DataFrame(
        [{"Ток": float(current_a), "Напряжение": float(voltage_v), "Температура": float(temperature_c)}]
    )
    features = build_ml_features(sample)
    prediction = int(model.predict(features)[0])
    score = float(model.decision_function(features)[0])
    physics = compute_latest_physics(sample)
    return prediction, score, physics


def is_parameter_anomaly(data: pd.DataFrame, parameter: str) -> pd.Series:
    values = data[parameter].astype(float)
    if parameter == "Ток":
        return (values > CURRENT_CRITICAL_A) | (values < 5)
    if parameter == "Напряжение":
        return (values < VOLTAGE_LOW_V) | (values > VOLTAGE_HIGH_V)
    return values >= TEMPERATURE_CRITICAL_C


# =============================================================================
# ГРАФИКИ И HTML-ТАБЛИЦЫ
# =============================================================================

def add_reference_zones(fig: go.Figure, parameter: str) -> None:
    if parameter == "Ток":
        fig.add_hrect(y0=10, y1=20, fillcolor="rgba(79,70,229,0.10)", line_width=0, layer="below")
        fig.add_hrect(y0=20, y1=40, fillcolor="rgba(255,140,0,0.09)", line_width=0, layer="below")
        fig.add_hrect(y0=40, y1=65, fillcolor="rgba(255,140,0,0.14)", line_width=0, layer="below")
        fig.add_hline(y=10, line_dash="dot", line_color="#4F46E5", opacity=0.9)
        fig.add_hline(y=20, line_dash="dot", line_color="#4F46E5", opacity=0.9)
        fig.add_hline(y=40, line_dash="dash", line_color="#FF8C00", opacity=0.95)
    elif parameter == "Напряжение":
        fig.add_hrect(y0=370, y1=390, fillcolor="rgba(79,70,229,0.11)", line_width=0, layer="below")
        fig.add_hrect(y0=355, y1=370, fillcolor="rgba(255,140,0,0.09)", line_width=0, layer="below")
        fig.add_hrect(y0=390, y1=405, fillcolor="rgba(255,140,0,0.09)", line_width=0, layer="below")
        fig.add_hrect(y0=340, y1=355, fillcolor="rgba(255,140,0,0.14)", line_width=0, layer="below")
        fig.add_hrect(y0=405, y1=420, fillcolor="rgba(255,140,0,0.14)", line_width=0, layer="below")
        fig.add_hline(y=370, line_dash="dot", line_color="#4F46E5", opacity=0.9)
        fig.add_hline(y=390, line_dash="dot", line_color="#4F46E5", opacity=0.9)
        fig.add_hline(y=380, line_dash="dash", line_color="#00F0FF", opacity=0.8)
    else:
        fig.add_hrect(y0=50, y1=70, fillcolor="rgba(79,70,229,0.11)", line_width=0, layer="below")
        fig.add_hrect(y0=70, y1=90, fillcolor="rgba(255,140,0,0.10)", line_width=0, layer="below")
        fig.add_hrect(y0=90, y1=130, fillcolor="rgba(255,140,0,0.15)", line_width=0, layer="below")
        fig.add_hline(y=50, line_dash="dot", line_color="#4F46E5", opacity=0.9)
        fig.add_hline(y=70, line_dash="dot", line_color="#4F46E5", opacity=0.9)
        fig.add_hline(y=90, line_dash="dash", line_color="#FF8C00", opacity=0.95)


def make_overview_chart(data: pd.DataFrame, parameter: str) -> go.Figure:
    meta = PARAMETERS[parameter]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["Время"],
            y=data[parameter],
            mode="lines+markers",
            name=f"{parameter}, {meta['unit']}",
            line={"color": meta["color"], "width": 2.7},
            marker={"size": 6, "color": meta["color"], "opacity": 0.82, "line": {"width": 0.6, "color": "#F8FAFC"}},
            hovertemplate="%{x|%d.%m.%Y %H:%M:%S}<br>"
            + f"{parameter}: %{{y:.2f}} {meta['unit']}<extra></extra>",
        )
    )
    average = float(data[parameter].mean())
    fig.add_hline(
        y=average,
        line_dash="dash",
        line_color="#FF8C00",
        line_width=1.5,
        annotation_text=f"Среднее {average:.1f} {meta['unit']}",
        annotation_position="top left",
        annotation_font_color="#FFB454",
        annotation_font_size=9,
    )
    add_reference_zones(fig, parameter)
    fig.update_layout(
        title={"text": meta["description"], "x": 0.035, "xanchor": "left", "font": {"size": 14, "color": "#F8FAFC"}},
        height=355,
        margin={"l": 16, "r": 13, "t": 53, "b": 45},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(5,10,20,0.62)",
        font={"family": "Montserrat, sans-serif", "color": "#CBD5E1", "size": 10},
        hovermode="x unified",
        showlegend=False,
    )
    fig.update_xaxes(
        title="Дата и время",
        tickformat="%H:%M\n%d.%m",
        showgrid=True,
        gridcolor="rgba(148,163,184,0.13)",
        linecolor="rgba(148,163,184,0.28)",
        tickfont={"color": "#A5B4FC", "size": 9},
    )
    fig.update_yaxes(
        title=f"{parameter}, {meta['unit']}",
        range=meta["range"],
        showgrid=True,
        gridcolor="rgba(148,163,184,0.13)",
        linecolor="rgba(148,163,184,0.28)",
        tickfont={"color": "#CBD5E1", "size": 9},
    )
    return fig


def make_history_chart(data: pd.DataFrame, parameter: str, title_suffix: str = "") -> go.Figure:
    meta = PARAMETERS[parameter]
    fig = go.Figure()
    if data.empty:
        fig.update_layout(
            title="Нет измерений за выбранный период",
            height=510,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(5,10,20,0.62)",
            font={"family": "Montserrat, sans-serif", "color": "#CBD5E1"},
        )
        return fig

    fig.add_trace(
        go.Scatter(
            x=data["Время"],
            y=data[parameter],
            mode="lines",
            name=f"{parameter}, {meta['unit']}",
            line={"color": meta["color"], "width": 2.2},
            fill="tozeroy",
            fillcolor="rgba(0,240,255,0.035)" if parameter == "Ток" else "rgba(79,70,229,0.045)",
            hovertemplate="%{x|%d.%m.%Y %H:%M}<br>"
            + f"{parameter}: %{{y:.2f}} {meta['unit']}<extra></extra>",
        )
    )
    average = float(data[parameter].mean())
    fig.add_hline(
        y=average,
        line_dash="dash",
        line_color="#FF8C00",
        line_width=1.8,
        annotation_text=f"Среднее: {average:.2f} {meta['unit']}",
        annotation_position="top left",
        annotation_font_color="#FFB454",
    )
    add_reference_zones(fig, parameter)

    anomaly_mask = is_parameter_anomaly(data, parameter)
    anomaly_data = data.loc[anomaly_mask]
    if not anomaly_data.empty:
        fig.add_trace(
            go.Scatter(
                x=anomaly_data["Время"],
                y=anomaly_data[parameter],
                mode="markers",
                name="Аномальные точки",
                marker={"color": "#FF8C00", "size": 6, "symbol": "circle-open", "line": {"width": 1.6}},
                hovertemplate="Отклонение<br>%{x|%d.%m.%Y %H:%M}<br>%{y:.2f} " + meta["unit"] + "<extra></extra>",
            )
        )

    fig.update_layout(
        title={
            "text": f"{meta['description']} · {title_suffix}" if title_suffix else meta["description"],
            "x": 0.025,
            "xanchor": "left",
            "font": {"size": 16, "color": "#F8FAFC"},
        },
        height=520,
        margin={"l": 25, "r": 20, "t": 60, "b": 35},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(5,10,20,0.62)",
        font={"family": "Montserrat, sans-serif", "color": "#CBD5E1", "size": 11},
        hovermode="x unified",
        showlegend=True,
        legend={"orientation": "h", "y": 1.08, "x": 1, "xanchor": "right", "font": {"size": 10}},
    )
    fig.update_xaxes(
        title="Дата и время измерения",
        showgrid=True,
        gridcolor="rgba(148,163,184,0.13)",
        tickformat="%d.%m.%Y<br>%H:%M",
        rangeslider={"visible": False},
    )
    fig.update_yaxes(
        title=f"{parameter}, {meta['unit']}",
        range=meta["range"],
        showgrid=True,
        gridcolor="rgba(148,163,184,0.13)",
    )
    return fig


def make_html_table(headers: list[str], rows: list[tuple[str, ...]]) -> str:
    header_html = "".join(f"<th>{html.escape(str(item))}</th>" for item in headers)
    row_html = []
    for row in rows:
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        row_html.append(f"<tr>{cells}</tr>")
    return (
        '<div class="docs-table-wrap"><table class="requirements-table">'
        f"<thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(row_html)}</tbody></table></div>"
    )


def safe_cell(value: str, strong: bool = False) -> str:
    cleaned = html.escape(value)
    return f"<strong>{cleaned}</strong>" if strong else cleaned