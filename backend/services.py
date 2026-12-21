from __future__ import annotations

import html
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest

from config import (
    CURRENT_CRITICAL_A,
    CURRENT_WARNING_A,
    DB_PATH,
    FACILITIES,
    PARAMETERS,
    TEMPERATURE_CRITICAL_C,
    TEMPERATURE_WARNING_C,
    VOLTAGE_HIGH_V,
    VOLTAGE_LOW_V,
)


# =============================================================================
# ФИЗИЧЕСКАЯ МОДЕЛЬ ПОДСТАНЦИИ И СЦЕНАРИИ СИМУЛЯЦИИ
# =============================================================================

LINE_NO_LOAD_VOLTAGE_V = 386.0     # Напряжение холостого хода, В
LINE_IMPEDANCE_OHM = 0.4           # Эквивалентное сопротивление линии, Ом
BASE_THERMAL_TEMP_C = 46.0         # Базовая температура (среда + потери ХХ), °C
JOULE_HEATING_COEFF = 0.062        # Коэффициент нагрева Джоуля–Ленца, °C/А²
THERMAL_INERTIA_ALPHA = 0.45       # Скорость теплового отклика в БД (0..1)
TELEMETRY_MODEL_VERSION = "physics_v2"
LIVE_TICK_SECONDS = 2.0

ML_FEATURE_COLUMNS = [
    "Ток",
    "Напряжение",
    "Температура",
    "Мощность_кВА",
    "Невязка_T",
    "Лямбда_I",
    "Лямбда_T",
]

SCENARIOS: dict[str, str] = {
    "normal": "Штатный режим",
    "overload": "Перегрузка линии",
    "overheat": "Локальный перегрев",
    "leakage": "Утечка / пробой",
    "voltage_fault": "Сбой напряжения",
    "manual": "Ручной ввод",
}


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


def create_scenario_state(mode: str = "normal", seed: int | None = None) -> dict[str, Any]:
    """Создает параметры живого сценария со случайным характером развития."""
    if seed is None:
        seed = int(time.time_ns() % 1_000_000_000)
    rng = np.random.default_rng(seed)

    profile_map = {
        "normal": "steady",
        "manual": "manual_target",
        "overload": str(rng.choice(["slow_ramp", "step_surge", "wave_peak"])),
        "overheat": str(rng.choice(["creeping", "step_fault"])),
        "leakage": str(rng.choice(["intermittent", "escalating"])),
        "voltage_fault": str(rng.choice(["sag", "swell", "oscillation"])),
    }

    profile = profile_map.get(mode, "steady")
    labels = {
        "steady": "плавная стабилизация",
        "manual_target": "плавное следование за уставками",
        "slow_ramp": "плавный разгон",
        "step_surge": "ступенчатый скачок",
        "wave_peak": "пульсирующая перегрузка",
        "creeping": "медленный дрейф нагрева",
        "step_fault": "резкий перегрев узла",
        "intermittent": "импульсные пробои",
        "escalating": "нарастающая утечка",
        "sag": "глубокая просадка",
        "swell": "перенапряжение",
        "oscillation": "раскачка сети",
    }

    return {
        "mode": mode,
        "title": SCENARIOS.get(mode, mode),
        "profile": profile,
        "profile_label": labels.get(profile, profile),
        "tick": 0,
        "seed": seed,
        "ramp_steps": int(rng.integers(9, 18)),
        "peak_delta_i": float(rng.uniform(22.0, 34.0)),
        "peak_heat": float(rng.uniform(36.0, 56.0)),
        "heat_rate": float(rng.uniform(1.8, 3.6)),
        "voltage_delta": float(rng.uniform(24.0, 35.0)),
        "spike_prob": float(rng.uniform(0.35, 0.65)),
    }


def step_monitoring_data(
    df: pd.DataFrame,
    scenario_state: dict[str, Any],
    facility: str,
    manual_targets: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Генерирует следующий шаг лайв-телеметрии с физикой и сохраняет его в SQLite."""
    work = df.copy()
    last = work.iloc[-1]
    prev_i = float(last["Ток"])
    prev_u = float(last["Напряжение"])
    prev_t = float(last["Температура"])
    prev_ts = pd.Timestamp(last["Время"])

    now_ts = pd.Timestamp.now().floor("s")
    next_ts = max(now_ts, prev_ts + pd.Timedelta(seconds=1))

    tick = int(scenario_state.get("tick", 0)) + 1
    scenario_state["tick"] = tick
    rng = np.random.default_rng(int(scenario_state.get("seed", 42)) + tick * 7919)

    mode = scenario_state.get("mode", "normal")
    profile = scenario_state.get("profile", "steady")

    if mode == "manual" and manual_targets is not None:
        t_i = float(manual_targets.get("current", 15.0))
        t_u = float(manual_targets.get("voltage", 380.0))
        t_t = float(manual_targets.get("temperature", 60.0))
        new_i = float(np.clip(prev_i + 0.28 * (t_i - prev_i) + rng.normal(0.0, 0.35), 0.0, 100.0))
        new_u = float(np.clip(prev_u + 0.32 * (t_u - prev_u) + rng.normal(0.0, 0.75), 300.0, 450.0))
        new_t = float(np.clip(prev_t + 0.24 * (t_t - prev_t) + rng.normal(0.0, 0.35), 0.0, 150.0))
    else:
        ramp_steps = max(4, int(scenario_state.get("ramp_steps", 12)))
        progress = min(1.0, tick / ramp_steps)

        target_i = 15.0 + 1.8 * np.sin(tick * 0.16)
        i_inertia = 0.42
        i_noise = 0.85
        extra_heat = 0.0
        extra_u = 0.0
        u_noise = 2.0
        thermal_alpha = 0.30

        if mode == "overload":
            peak_di = float(scenario_state.get("peak_delta_i", 28.0))
            if profile == "slow_ramp":
                target_i = 15.0 + progress * peak_di
                i_inertia = 0.32
            elif profile == "step_surge":
                if tick < 3:
                    target_i = 18.0
                elif tick < 7:
                    target_i = 28.0 + rng.uniform(-1.5, 2.5)
                    i_inertia = 0.65
                else:
                    target_i = 15.0 + peak_di
                    i_inertia = 0.72
            else:
                target_i = 15.0 + progress * peak_di + 5.0 * np.sin(tick * 0.95)
                i_inertia = 0.48
            thermal_alpha = 0.24

        elif mode == "overheat":
            peak_heat = float(scenario_state.get("peak_heat", 46.0))
            heat_rate = float(scenario_state.get("heat_rate", 2.5))
            if profile == "creeping":
                extra_heat = min(peak_heat, tick * heat_rate)
                thermal_alpha = 0.28
            else:
                burst = 1.0 if tick >= 3 else 0.3
                extra_heat = min(peak_heat + 10.0, tick * heat_rate * 1.45 * burst)
                thermal_alpha = 0.40

        elif mode == "leakage":
            spike_prob = float(scenario_state.get("spike_prob", 0.45))
            if profile == "intermittent":
                base_leak = min(14.0, tick * 0.75)
                spike = rng.uniform(11.0, 26.0) if rng.random() < spike_prob else 0.0
                target_i = 15.0 + base_leak + spike
                i_inertia = 0.78
                i_noise = 1.8
                extra_u = -0.35 * spike
                u_noise = 4.5
            else:
                target_i = 15.0 + min(30.0, tick * 1.55) + rng.normal(0.0, 2.8)
                i_inertia = 0.58
                i_noise = 2.4
                extra_u = -min(16.0, tick * 0.8)
                u_noise = 4.0
            thermal_alpha = 0.26

        elif mode == "voltage_fault":
            v_delta = float(scenario_state.get("voltage_delta", 28.0))
            if profile == "sag":
                extra_u = -progress * v_delta
                u_noise = 3.2
            elif profile == "swell":
                extra_u = progress * (v_delta * 0.9)
                u_noise = 3.2
            else:
                extra_u = (0.4 + 0.6 * progress) * v_delta * np.sin(tick * 1.15)
                u_noise = 5.5

        new_i = float(np.clip(prev_i + i_inertia * (target_i - prev_i) + rng.normal(0.0, i_noise), 2.0, 95.0))
        new_u = float(np.clip(expected_voltage_v(new_i) + extra_u + rng.normal(0.0, u_noise), 305.0, 445.0))

        t_eq = float(expected_temperature_c(new_i)) + extra_heat
        new_t = float(np.clip(prev_t + thermal_alpha * (t_eq - prev_t) + rng.normal(0.0, 0.55), 18.0, 145.0))

    new_row = pd.DataFrame(
        [{"Время": next_ts, "Ток": new_i, "Напряжение": new_u, "Температура": new_t}]
    )
    updated = pd.concat([work, new_row], ignore_index=True).tail(100).reset_index(drop=True)
    append_measurement(facility, updated.iloc[-1])
    return updated


def evaluate_system_status_with_model(data: pd.DataFrame, model: IsolationForest) -> dict[str, Any]:
    """Комплексная оценка состояния с переданной моделью (безопасно для фонового потока)."""
    features = build_ml_features(data).tail(1)
    prediction = int(model.predict(features)[0])
    ai_score = float(model.decision_function(features)[0])
    ai_class = "аномалия" if prediction == -1 else "норма"

    physics = compute_latest_physics(data)
    latest = data.iloc[-1]

    i_val = float(latest["Ток"])
    u_val = float(latest["Напряжение"])
    t_val = float(latest["Температура"])

    critical_reasons: list[str] = []
    warning_reasons: list[str] = []

    if i_val > CURRENT_CRITICAL_A:
        critical_reasons.append(f"Ток нагрузки {i_val:.1f} А превысил критический предел (> {CURRENT_CRITICAL_A:.0f} А).")
    elif i_val > CURRENT_WARNING_A or i_val < 5.0:
        warning_reasons.append(f"Ток нагрузки {i_val:.1f} А вышел за штатный диапазон (10–20 А).")

    if t_val >= TEMPERATURE_CRITICAL_C:
        critical_reasons.append(f"Температура узла {t_val:.1f} °C достигла критического уровня (≥ {TEMPERATURE_CRITICAL_C:.0f} °C).")
    elif t_val > TEMPERATURE_WARNING_C:
        warning_reasons.append(f"Температура {t_val:.1f} °C вошла в зону повышенного нагрева (> {TEMPERATURE_WARNING_C:.0f} °C).")

    if u_val < 355.0 or u_val > 405.0:
        critical_reasons.append(f"Напряжение сети {u_val:.1f} В в критической зоне (< 355 В или > 405 В).")
    elif u_val < VOLTAGE_LOW_V or u_val > VOLTAGE_HIGH_V:
        warning_reasons.append(f"Отклонение напряжения {u_val:.1f} В от нормы (370–390 В).")

    if abs(physics["thermal_residual"]) > 10.0:
        warning_reasons.append(
            f"Избыточный нагрев не по току: факт {t_val:.1f} °C при ожидаемой {physics['t_expected']:.1f} °C "
            f"(невязка ΔT = {physics['thermal_residual']:+.1f} °C)."
        )

    if abs(physics["lambda_i"]) > 4.0:
        warning_reasons.append(f"Резкий скачок динамики тока (λ_I = {physics['lambda_i']:+.2f} А/шаг).")

    if abs(physics["lambda_t"]) > 2.2:
        warning_reasons.append(f"Ускоренный темп нагрева (λ_T = {physics['lambda_t']:+.2f} °C/шаг).")

    if ai_class == "аномалия":
        warning_reasons.append(f"AI Core (IsolationForest) классифицировал точку как аномальную (score {ai_score:.3f}).")

    if critical_reasons:
        level = "critical"
        reasons = critical_reasons + warning_reasons
        recommendation = "Немедленно переключить нагрузку на резервный ввод и направить дежурную бригаду для осмотра."
    elif warning_reasons:
        level = "warning"
        reasons = warning_reasons
        recommendation = "Раннее предупреждение: проверить тепловой контакт, изоляцию и динамику тренда до перехода в аварию."
    else:
        level = "normal"
        reasons = ["Параметры, физическая модель (Джоуль–Ленц / закон Ома) и динамика в норме."]
        recommendation = "Продолжать штатный мониторинг."

    return {
        "level": level,
        "ai_class": ai_class,
        "ai_score": ai_score,
        "physics": physics,
        "reasons": reasons,
        "recommendation": recommendation,
    }


# =============================================================================
# ЛОКАЛЬНЫЙ JSON-СЕРВЕР И ФОНОВЫЙ ДВИЖОК ЛАЙВ-ТЕЛЕМЕТРИИ
# =============================================================================

class _TelemetryHTTPHandler(BaseHTTPRequestHandler):
    engine_ref: "LiveTelemetryEngine"

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] != "/telemetry":
            self.send_response(404)
            self.end_headers()
            return

        payload = self.engine_ref.get_chart_json_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        return


class LiveTelemetryEngine:
    """Фоновый генератор телеметрии + мини-сервер JSON для графиков без мерцания."""

    def __init__(self, facility: str = FACILITIES[0]) -> None:
        self._lock = threading.Lock()
        self.facility = facility
        self.live_enabled = True
        self.scenario_state = create_scenario_state("normal")
        self.manual_targets = {"current": 15.0, "voltage": 380.0, "temperature": 60.0}
        self.last_status_level = "normal"
        self.override = False
        self.api_port = 0
        facility_index = FACILITIES.index(facility) if facility in FACILITIES else 0
        self.data = create_monitoring_data(emergency=False, seed=20261125 + facility_index * 101)
        self._model = train_anomaly_model(facility=facility)
        self.status = evaluate_system_status_with_model(self.data, self._model)
        self._started = False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._start_http_server()
            worker = threading.Thread(target=self._run_loop, name="LiveTelemetryWorker", daemon=True)
            worker.start()

    def _start_http_server(self) -> None:
        parent = self

        class Handler(_TelemetryHTTPHandler):
            engine_ref = parent

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        self.api_port = int(server.server_address[1])
        http_thread = threading.Thread(target=server.serve_forever, name="TelemetryJSONServer", daemon=True)
        http_thread.start()

    def _run_loop(self) -> None:
        while True:
            time.sleep(LIVE_TICK_SECONDS)
            try:
                with self._lock:
                    if self.live_enabled:
                        self._step_locked()
            except Exception:
                pass

    def _step_locked(self) -> None:
        self.data = step_monitoring_data(
            self.data,
            self.scenario_state,
            self.facility,
            manual_targets=self.manual_targets,
        )
        self.status = evaluate_system_status_with_model(self.data, self._model)
        self._log_transition_locked(self.status)

    def _log_transition_locked(self, status: dict[str, Any]) -> None:
        level = status["level"]
        prev_level = self.last_status_level
        if level == prev_level:
            return

        if level == "warning" and prev_level == "normal":
            add_event(
                self.facility,
                "Раннее предупреждение ИИ",
                "Предупреждение",
                "I / U / T / ΔT / λ",
                status["reasons"][0],
            )
        elif level == "critical":
            add_event(
                self.facility,
                "Критическая тревога",
                "Критический",
                "I / U / T",
                status["reasons"][0],
            )
        elif level == "normal" and prev_level in ("warning", "critical"):
            add_event(
                self.facility,
                "Возврат в штатный режим",
                "Информация",
                "—",
                "Параметры, физическая модель и динамика стабилизировались.",
            )
        self.last_status_level = level

    def get_chart_json_bytes(self) -> bytes:
        with self._lock:
            df = self.data
            payload = {
                "timestamps": [pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S") for ts in df["Время"]],
                "series": {
                    "Ток": [round(float(v), 2) for v in df["Ток"]],
                    "Напряжение": [round(float(v), 2) for v in df["Напряжение"]],
                    "Температура": [round(float(v), 2) for v in df["Температура"]],
                },
            }
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def step_once(self) -> None:
        with self._lock:
            self._step_locked()

    def set_live_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.live_enabled = bool(enabled)

    def set_override(self, override: bool) -> None:
        with self._lock:
            self.override = bool(override)

    def set_facility(self, facility: str) -> None:
        with self._lock:
            if facility != self.facility:
                self.facility = facility
                self._model = train_anomaly_model(facility=facility)
                facility_index = FACILITIES.index(facility) if facility in FACILITIES else 0
                self.data = create_monitoring_data(emergency=False, seed=20261125 + facility_index * 101)
                self.status = evaluate_system_status_with_model(self.data, self._model)

    def set_scenario(self, mode: str) -> dict[str, Any]:
        with self._lock:
            self.scenario_state = create_scenario_state(mode)
            self.override = False
            sc = dict(self.scenario_state)
            severity = "Информация" if mode == "normal" else "Предупреждение"
            add_event(
                self.facility,
                f"Запущен сценарий: {sc['title']}",
                severity,
                "I / U / T",
                f"Характер развития: {sc['profile_label']}.",
            )
            if self.live_enabled:
                self._step_locked()
            return sc

    def set_manual_targets(self, current_a: float, voltage_v: float, temperature_c: float) -> None:
        with self._lock:
            self.manual_targets = {
                "current": float(current_a),
                "voltage": float(voltage_v),
                "temperature": float(temperature_c),
            }

    def retrain_model(self) -> None:
        with self._lock:
            self._model = train_anomaly_model(facility=self.facility)
            self.status = evaluate_system_status_with_model(self.data, self._model)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "data": self.data.copy(),
                "scenario_state": dict(self.scenario_state),
                "status": self.status,
                "live_enabled": self.live_enabled,
                "override": self.override,
                "manual_targets": dict(self.manual_targets),
                "api_port": self.api_port,
            }


@st.cache_resource(show_spinner=False)
def get_live_engine() -> LiveTelemetryEngine:
    initialize_database()
    engine = LiveTelemetryEngine(FACILITIES[0])
    engine.start()
    return engine


@st.cache_resource(show_spinner=False)
def get_plotly_js_bundle() -> str:
    """Читает локальный plotly.min.js из пакета plotly для работы без интернета."""
    pkg_js = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
    if pkg_js.exists():
        return pkg_js.read_text(encoding="utf-8")
    return ""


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
    """Создает локальную БД, включает WAL, заполняет год согласованных данных и архивирует старое."""
    with db_session() as connection:
        connection.execute("PRAGMA journal_mode=WAL;")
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
    """Создает стартовые 100 точек телеметрии с физически согласованными параметрами."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("s"), periods=100, freq="2s")

    current, voltage, temperature = _generate_physical_series(
        length=100,
        rng=rng,
        phase=0.0,
        step_hours=2.0 / 3600.0,
    )

    if emergency:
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
# ГРАФИКИ ИСТОРИИ (ДЛЯ АРХИВА) И HTML-ТАБЛИЦЫ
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


def make_history_chart(
    data: pd.DataFrame,
    parameter: str,
    title_suffix: str = "",
    uirevision_key: str | None = None,
) -> go.Figure:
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
            hovertemplate="%{x|%d.%m.%Y %H:%M:%S}<br>"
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
                hovertemplate="Отклонение<br>%{x|%d.%m.%Y %H:%M:%S}<br>%{y:.2f} " + meta["unit"] + "<extra></extra>",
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
        uirevision=uirevision_key or f"history_{parameter}",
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