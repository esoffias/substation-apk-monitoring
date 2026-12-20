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
    """Создает локальную БД, заполняет год синтетических данных и архивирует старое."""
    with db_session() as connection:
        connection.executescript(
            """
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

        # В командной версии оставляем только один объект — ферму «Рассвет».
        for table in ("telemetry", "telemetry_archive", "events", "repairs", "equipment"):
            connection.execute(
                f"DELETE FROM {table} WHERE facility != ?",
                (FACILITIES[0],),
            )

        total_rows = connection.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
        if total_rows == 0:
            now_hour = pd.Timestamp.now().floor("h")
            date_index = pd.date_range(end=now_hour, periods=365 * 24, freq="h")
            seed_events: list[tuple[str, str, str, str, str, str]] = []

            for facility_index, facility in enumerate(FACILITIES):
                rng = np.random.default_rng(20261125 + facility_index * 173)
                phase = facility_index * 0.7
                t = np.linspace(0, 4 * np.pi, len(date_index))

                current = 15.0 + 1.25 * np.sin(t + phase) + rng.normal(0, 1.8, len(date_index))
                voltage = 380.0 + rng.normal(0, 4.0, len(date_index)) + 1.2 * np.sin(t / 2 + phase)
                temperature = 60.0 + 2.3 * np.sin(t + phase) + rng.normal(0, 2.4, len(date_index))

                episode_specs = [
                    (1150 + facility_index * 37, 5, 12.0, 8.0, -7.0),
                    (3900 + facility_index * 29, 4, 17.0, 23.0, -12.0),
                    (6900 - facility_index * 23, 6, 10.0, 14.0, -8.0),
                ]
                for start, length, current_add, temp_add, voltage_add in episode_specs:
                    end = min(start + length, len(date_index))
                    current[start:end] += current_add
                    temperature[start:end] += temp_add
                    voltage[start:end] += voltage_add

                rows = [
                    (
                        facility,
                        timestamp.to_pydatetime().isoformat(timespec="seconds"),
                        float(max(0, current_value)),
                        float(voltage_value),
                        float(max(0, temperature_value)),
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

                for offset, parameter, description in [
                    (1150 + facility_index * 37, "Температура", "Учебный эпизод повышения температуры в исторических данных."),
                    (3900 + facility_index * 29, "Ток", "Учебный эпизод отклонения тока нагрузки."),
                    (6900 - facility_index * 23, "Напряжение", "Учебный эпизод отклонения напряжения сети."),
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

            connection.executemany(
                """INSERT INTO events
                   (facility, timestamp, event_type, severity, parameter, description)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                seed_events,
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
# ДАННЫЕ МОНИТОРИНГА И МОДЕЛЬ ИИ
# =============================================================================

def create_monitoring_data(emergency: bool, seed: int) -> pd.DataFrame:
    """Создает 100 учебных точек телеметрии с минутным шагом."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("s"), periods=100, freq="min")
    current = rng.normal(loc=15.0, scale=2.0, size=100)
    voltage = rng.normal(loc=380.0, scale=5.0, size=100)
    temperature = rng.normal(loc=60.0, scale=3.0, size=100)

    if emergency:
        current[-10:] = rng.normal(loc=45.0, scale=5.0, size=10)
        temperature[-10:] = rng.normal(loc=110.0, scale=10.0, size=10)

    return pd.DataFrame(
        {
            "Время": timestamps,
            "Ток": np.clip(current, 0, None),
            "Напряжение": voltage,
            "Температура": np.clip(temperature, 0, None),
        }
    )


def train_anomaly_model(seed: int = 42) -> IsolationForest:
    rng = np.random.default_rng(seed)
    normal_samples = pd.DataFrame(
        {
            "Ток": rng.normal(15.0, 2.0, 900),
            "Напряжение": rng.normal(380.0, 5.0, 900),
            "Температура": rng.normal(60.0, 3.0, 900),
        }
    )
    model = IsolationForest(n_estimators=160, contamination=0.025, random_state=seed)
    model.fit(normal_samples)
    return model


@st.cache_resource(show_spinner=False)
def get_ai_model() -> IsolationForest:
    return train_anomaly_model()


def classify_last_point(data: pd.DataFrame) -> tuple[str, float]:
    model = get_ai_model()
    point = data[["Ток", "Напряжение", "Температура"]].tail(1)
    prediction = int(model.predict(point)[0])
    score = float(model.decision_function(point)[0])
    return ("аномалия" if prediction == -1 else "норма", score)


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