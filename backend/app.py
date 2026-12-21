from __future__ import annotations

import html
import textwrap
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import (
    APP_TITLE,
    CURRENT_CRITICAL_A,
    CURRENT_WARNING_A,
    CUSTOM_CSS,
    FACILITIES,
    FUNCTIONAL_REQUIREMENTS,
    NON_FUNCTIONAL_REQUIREMENTS,
    PARAMETERS,
    TEMPERATURE_CRITICAL_C,
    TEMPERATURE_WARNING_C,
    VOLTAGE_HIGH_V,
    VOLTAGE_LOW_V,
    create_favicon,
)
from panorama_tour import render_panorama_page
from services import (
    add_event,
    classify_simulator_point,
    get_live_engine,
    get_plotly_js_bundle,
    is_parameter_anomaly,
    make_history_chart,
    make_html_table,
    read_equipment,
    read_events,
    read_repairs,
    read_telemetry,
    safe_cell,
)


# =============================================================================
# 1. НАСТРОЙКИ СТРАНИЦЫ, СТИЛИ И ФОНОВЫЙ ДВИЖОК
# =============================================================================

st.set_page_config(
    page_title="Подстанция АПК | Интеллектуальный мониторинг",
    page_icon=create_favicon(),
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": "Демонстрационная платформа мониторинга электрических подстанций агропромышленного комплекса.",
    },
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <style>
    html body [data-stale="true"],
    html body div[data-stale="true"],
    html body [data-testid="stVerticalBlock"][data-stale="true"],
    html body .element-container[data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

engine = get_live_engine()


def initialize_session_state() -> None:
    defaults = {
        "facility": FACILITIES[0],
        "main_page": "Мониторинг",
        "archive_section": "История измерений",
        "simulator_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# =============================================================================
# 2. ДИАЛОГОВЫЕ ОКНА
# =============================================================================

@st.dialog("Меню платформы", width="medium")
def show_menu_dialog() -> None:
    st.markdown(
        """
        <div class="reference-section">
            <h4>Разделы платформы</h4>
            <p><strong>Мониторинг</strong> — фоновая лайв-генерация, сценарии сбоев, ручной ввод уставок и 3-уровневое предупреждение AI Core.</p>
            <p><strong>Симулятор</strong> — устаревшая вкладка точечной проверки параметров (функционал перенесён в «Мониторинг»).</p>
            <p><strong>3D-осмотр</strong> — интерактивная панорама подстанции с последними показаниями из БД.</p>
            <p><strong>Архив и обслуживание</strong> — история измерений, ремонтных работ, оборудования и событий.</p>
            <p><strong>Документация</strong> — системные требования, роли пользователей, термины и правила платформы.</p>
        </div>
        <div class="reference-section">
            <h4>Логика архитектуры</h4>
            <p>Фоновый поток IoT → SQLite WAL Pipeline → AI Core (IsolationForest + физика + λ) → UI диспетчера.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.dialog("О команде", width=540)
def show_author_dialog() -> None:
    st.html(
        textwrap.dedent("""
        <div class="author-dialog-panel">
            <div class="author-kicker">ПРОЕКТ · МОНИТОРИНГ АПК</div>
            <h2>Платформа интеллектуального мониторинга электрических подстанций</h2>

            <h3>О проекте</h3>
            <p class="author-intro">Это демонстрационная веб-платформа для наблюдения за состоянием электрических подстанций агропромышленного комплекса.</p>
            <p>Сайт отображает параметры тока, напряжения и температуры, строит графики измерений, показывает события и позволяет исследовать возможные отклонения с помощью аналитических методов и алгоритмов искусственного интеллекта.</p>

            <h3>Актуальность и польза</h3>
            <p>Надёжное электроснабжение важно для бесперебойной работы ферм, элеваторов, птицефабрик и другого оборудования АПК. Своевременное обнаружение необычных изменений помогает обратить внимание на потенциальные неисправности, оценить состояние оборудования и планировать техническое обслуживание заранее.</p>
            <p class="author-note">Платформа предназначена для демонстрации возможностей мониторинга и анализа данных. Показания и аварийные сценарии являются программной симуляцией; сайт не подключён к промышленным датчикам и не управляет реальной электроустановкой.</p>

            <h3>Благодарность</h3>
            <p>Благодарю за интерес к проекту и внимание к моей работе. Надеюсь, платформа поможет наглядно представить, как цифровые технологии и анализ данных могут способствовать повышению надёжности электроснабжения объектов агропромышленного комплекса.</p>

            <div class="author-footer">
                <span>КОМАНДА ПРОЕКТА</span>
                <span class="team-member">Болтикова Софья Александровна</span>
                <span class="team-member">Комарова Виктория Валерьевна</span>
                <span class="team-member">Костюкевич Никита Сергеевич</span>
            </div>
        </div>
        """).strip(),
    )


@st.dialog("Функциональные требования · F-01—F-12", width="large")
def show_functional_requirements() -> None:
    rows = [
        (safe_cell(req_id, True), safe_cell(name), safe_cell(description))
        for req_id, name, description in FUNCTIONAL_REQUIREMENTS
    ]
    st.markdown(
        "<p style='color:#64748B;font-size:0.78rem;'>Функциональные требования описывают действия, которые должна выполнять проектируемая система.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(make_html_table(["ID", "Название", "Описание требования"], rows), unsafe_allow_html=True)


@st.dialog("Нефункциональные требования · NF-01—NF-05", width="large")
def show_nonfunctional_requirements() -> None:
    rows = [
        (safe_cell(req_id, True), safe_cell(name), safe_cell(description))
        for req_id, name, description in NON_FUNCTIONAL_REQUIREMENTS
    ]
    st.markdown(
        "<p style='color:#64748B;font-size:0.78rem;'>Нефункциональные требования описывают показатели качества и условия работы системы.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(make_html_table(["ID", "Название", "Описание требования"], rows), unsafe_allow_html=True)


@st.dialog("Роли пользователей и права доступа", width="large")
def show_roles_dialog() -> None:
    roles = [
        (
            safe_cell("Диспетчер", True),
            safe_cell("Контролирует показатели и графики; принимает уведомления; анализирует состояние узлов; координирует передачу информации ремонтной бригаде."),
            safe_cell("Просмотр телеметрии, графиков, журнала событий и рекомендаций; регистрация и подтверждение уведомлений."),
        ),
        (
            safe_cell("Инженер", True),
            safe_cell("Проводит техническую диагностику и обслуживание; проверяет выявленные отклонения; фиксирует результаты осмотра и ремонта оборудования."),
            safe_cell("Просмотр технических параметров и диагностических данных; внесение результатов обслуживания и ремонта в журнал."),
        ),
    ]
    st.markdown(
        make_html_table(["Роль", "Обязанности", "Предусмотренные задачи"], roles),
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="docs-table-wrap" style="margin-top:1rem;padding:1rem;max-height:none;">
            <h4 style="color:#C8C1FF;margin-top:0;">Ограничения и правила использования</h4>
            <ul class="role-restrictions">
                <li>Демонстрационный интерфейс не выполняет физические переключения и не управляет реальным оборудованием.</li>
                <li>Нельзя использовать симуляционные показатели как подтвержденные измерения подстанции.</li>
                <li>Нельзя изменять реальные уставки релейной защиты или обходить аппаратные блокировки через этот прототип.</li>
                <li>Записи о ремонте и замене оборудования должны вноситься с проверкой фактических паспортных данных.</li>
                <li>Любые реальные работы на электроустановке выполняются только уполномоченным персоналом по регламентам организации.</li>
            </ul>
            <p style="color:#AAB7D1;font-size:0.74rem;">Роли «диспетчер» и «инженер» указаны в требовании NF-03. Детализация задач и ограничений является проектным описанием интерфейса.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.dialog("Термины и правила платформы", width="large")
def show_glossary_dialog() -> None:
    glossary_sections = [
        (
            "Основные понятия",
            """
            <p><strong>Электрическая подстанция</strong> — электроустановка, предназначенная для приема, преобразования и распределения электрической энергии.</p>
            <p><strong>АПК</strong> — агропромышленный комплекс; в рамках проекта рассматриваются фермы, элеваторы, птицефабрики и связанные объекты.</p>
            <p><strong>Предиктивное обслуживание</strong> — подход к техническому обслуживанию, при котором решения о проверке и ремонте принимаются на основе текущего состояния оборудования и тенденций изменения его параметров.</p>
            <p><strong>Требование системы</strong> — сформулированное условие или функция, которую должна обеспечивать проектируемая информационная система.</p>
            """,
        ),
        (
            "Электротехнические параметры",
            """
            <p><strong>Ток (I)</strong> — физическая величина, характеризующая направленное движение электрического заряда. В интерфейсе отображается в амперах (А).</p>
            <p><strong>Напряжение (U)</strong> — разность электрических потенциалов между двумя точками цепи. В интерфейсе отображается в вольтах (В).</p>
            <p><strong>Температура (T)</strong> — показатель теплового состояния оборудования. В интерфейсе отображается в градусах Цельсия (°C).</p>
            <p><strong>Перегрузка</strong> — режим, при котором ток или нагрузка превышает допустимый для конкретного оборудования уровень.</p>
            <p><strong>Короткое замыкание</strong> — аварийное соединение точек электрической цепи с различными потенциалами через малое сопротивление.</p>
            <p><strong>Утечка тока</strong> — прохождение части тока по нежелательному пути, например через поврежденную изоляцию или на землю.</p>
            """,
        ),
        (
            "Архитектура и искусственный интеллект",
            """
            <p><strong>IoT</strong> — слой датчиков и контроллеров, собирающих первичные данные об оборудовании и окружающей среде.</p>
            <p><strong>Pipeline</strong> — уровень передачи собранных данных к серверу и модулю обработки.</p>
            <p><strong>AI Core</strong> — модуль алгоритмов и математических моделей для анализа показателей, обнаружения аномалий и формирования прогнозов.</p>
            <p><strong>UI</strong> — пользовательский интерфейс, через который диспетчер просматривает графики, статусы и уведомления.</p>
            <p><strong>IsolationForest</strong> — алгоритм машинного обучения, который выявляет точки, статистически отличающиеся от основной массы наблюдений.</p>
            <p><strong>Аномалия</strong> — нетипичное значение или сочетание значений, которое требует дополнительной проверки.</p>
            """,
        ),
        (
            "Правила пользования платформой",
            """
            <p>1. Сначала выберите объект АПК, для которого требуется просмотреть показатели.</p>
            <p>2. Сравнивайте текущие значения с графиками, средним уровнем и отображенными ориентировочными диапазонами.</p>
            <p>3. При просмотре истории проверяйте дату и время каждой точки измерения.</p>
            <p>4. Используйте журнал событий для сопоставления отклонений с предупреждениями и действиями пользователя.</p>
            <p>5. Отделяйте демонстрационные данные от фактических измерений. В текущем прототипе показатели генерируются программно.</p>
            <p>6. Записи об оборудовании, производителе, контактах и сроках службы заполняйте по паспортам и документам конкретного оборудования.</p>
            """,
        ),
        (
            "Техника безопасности",
            """
            <p>Платформа предназначена для ознакомления с концепцией мониторинга и не заменяет эксплуатационную документацию, инструкции предприятия, нарядно-допускную систему или работу устройств релейной защиты.</p>
            <p>Не используйте учебные значения и демонстрационные пороги для выбора режимов работы реальной электроустановки.</p>
            <p>Не выполняйте переключения, ремонт, измерения или приближение к токоведущим частям на основании подсказок этого интерфейса.</p>
            <p>Работы на электроустановках выполняет только уполномоченный персонал с необходимой подготовкой, допуском и средствами защиты в соответствии с действующими правилами организации.</p>
            """,
        ),
    ]

    for title, body in glossary_sections:
        st.markdown(
            f'<div class="reference-section"><h4>{html.escape(title)}</h4>{body}</div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# 3. ВЕРХНЯЯ ПАНЕЛЬ И НАВИГАЦИЯ
# =============================================================================

nav_left, nav_center, nav_right = st.columns([1.25, 5.5, 1.4], vertical_alignment="center")
with nav_left:
    if st.button("☰  Меню", key="open_main_menu", width="stretch"):
        show_menu_dialog()
with nav_center:
    st.markdown(f'<div class="hero-title">{APP_TITLE}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">Интеллектуальная система контроля технического состояния</div>',
        unsafe_allow_html=True,
    )
with nav_right:
    if st.button("♙  О команде", key="open_author_info", width="stretch"):
        show_author_dialog()

st.markdown(
    '<div style="text-align:center;margin:-0.1rem 0 1.0rem;"><span class="status-pill"><span class="status-dot"></span> ДЕМОНСТРАЦИОННАЯ СРЕДА · ФОНОВАЯ СИМУЛЯЦИЯ С ЗАПИСЬЮ В БД</span></div>',
    unsafe_allow_html=True,
)

main_page = st.radio(
    "Основные разделы",
    ["Мониторинг", "Симулятор", "3D-осмотр", "Архив и обслуживание", "Документация"],
    horizontal=True,
    key="main_page",
    label_visibility="collapsed",
)


# =============================================================================
# 4. ЖИВЫЕ ГРАФИКИ БЕЗ МЕРЦАНИЯ (PLOTLY.JS + ЛОКАЛЬНЫЙ JSON-ПОТОК)
# =============================================================================

def _render_live_charts_panel(api_port: int) -> None:
    """Статичный блок 3 графиков: рендерится 1 раз, обновляется in-place через Plotly.restyle."""
    plotly_bundle = get_plotly_js_bundle()
    plotly_script = (
        f"<script>{plotly_bundle}</script>"
        if plotly_bundle
        else '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
{plotly_script}
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: 'Montserrat', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #E5E7EB;
    overflow: hidden;
  }}
  .charts-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    width: 100%;
    height: 410px;
  }}
  .chart-card {{
    position: relative;
    display: flex;
    flex-direction: column;
    background: rgba(10, 15, 29, 0.88);
    border: 1px solid rgba(79, 70, 229, 0.55);
    border-radius: 12px;
    padding: 10px 10px 6px;
    height: 100%;
    min-width: 0;
  }}
  .chart-card.is-hidden {{
    display: none;
  }}
  .chart-card.is-expanded {{
    grid-column: 1 / -1;
    height: 410px;
  }}
  .chart-card:fullscreen {{
    background: #060B17;
    padding: 18px 22px;
    border-radius: 0;
    border: none;
  }}
  .card-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 0 4px 4px;
    min-height: 28px;
  }}
  .card-title-group {{
    display: flex;
    align-items: baseline;
    gap: 10px;
    min-width: 0;
    overflow: hidden;
  }}
  .card-title {{
    font-size: 13px;
    font-weight: 700;
    color: #F8FAFC;
    white-space: nowrap;
  }}
  .card-stats {{
    font-size: 11px;
    color: #94A3B8;
    white-space: nowrap;
  }}
  .expand-btn {{
    flex-shrink: 0;
    width: 28px;
    height: 26px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 7px;
    border: 1px solid rgba(0, 240, 255, 0.45);
    background: rgba(79, 70, 229, 0.22);
    color: #E2E8F0;
    font-size: 14px;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }}
  .expand-btn:hover {{
    border-color: #FF8C00;
    background: rgba(255, 140, 0, 0.22);
    color: #FFFFFF;
  }}
  .plot-box {{
    flex: 1;
    width: 100%;
    min-height: 0;
  }}
</style>
</head>
<body>
<div class="charts-grid" id="chartsGrid">
  <div class="chart-card" id="card_0">
    <div class="card-header">
      <div class="card-title-group">
        <span class="card-title">Ток нагрузки</span>
        <span class="card-stats" id="stats_0">ср. —</span>
      </div>
      <button class="expand-btn" title="Развернуть график" onclick="toggleExpand(0)">⛶</button>
    </div>
    <div id="plot_0" class="plot-box"></div>
  </div>
  <div class="chart-card" id="card_1">
    <div class="card-header">
      <div class="card-title-group">
        <span class="card-title">Напряжение сети</span>
        <span class="card-stats" id="stats_1">ср. —</span>
      </div>
      <button class="expand-btn" title="Развернуть график" onclick="toggleExpand(1)">⛶</button>
    </div>
    <div id="plot_1" class="plot-box"></div>
  </div>
  <div class="chart-card" id="card_2">
    <div class="card-header">
      <div class="card-title-group">
        <span class="card-title">Температура оборудования</span>
        <span class="card-stats" id="stats_2">ср. —</span>
      </div>
      <button class="expand-btn" title="Развернуть график" onclick="toggleExpand(2)">⛶</button>
    </div>
    <div id="plot_2" class="plot-box"></div>
  </div>
</div>

<script>
(function() {{
  const API_URL = "http://127.0.0.1:{api_port}/telemetry";

  const SPECS = [
    {{
      key: "Ток",
      unit: "А",
      color: "#00F0FF",
      yRange: [0, 65],
      shapes: [
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 10, y1: 20, fillcolor: "rgba(79,70,229,0.10)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 20, y1: 40, fillcolor: "rgba(255,140,0,0.09)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 40, y1: 65, fillcolor: "rgba(255,140,0,0.14)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 10, y1: 10, line: {{ color: "#4F46E5", width: 1, dash: "dot" }} }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 20, y1: 20, line: {{ color: "#4F46E5", width: 1, dash: "dot" }} }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 40, y1: 40, line: {{ color: "#FF8C00", width: 1.3, dash: "dash" }} }}
      ]
    }},
    {{
      key: "Напряжение",
      unit: "В",
      color: "#9B8CFF",
      yRange: [340, 420],
      shapes: [
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 370, y1: 390, fillcolor: "rgba(79,70,229,0.11)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 355, y1: 370, fillcolor: "rgba(255,140,0,0.09)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 390, y1: 405, fillcolor: "rgba(255,140,0,0.09)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 340, y1: 355, fillcolor: "rgba(255,140,0,0.14)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 405, y1: 420, fillcolor: "rgba(255,140,0,0.14)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 370, y1: 370, line: {{ color: "#4F46E5", width: 1, dash: "dot" }} }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 390, y1: 390, line: {{ color: "#4F46E5", width: 1, dash: "dot" }} }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 380, y1: 380, line: {{ color: "#00F0FF", width: 1, dash: "dash" }} }}
      ]
    }},
    {{
      key: "Температура",
      unit: "°C",
      color: "#FFC266",
      yRange: [30, 130],
      shapes: [
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 50, y1: 70, fillcolor: "rgba(79,70,229,0.11)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 70, y1: 90, fillcolor: "rgba(255,140,0,0.10)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 90, y1: 130, fillcolor: "rgba(255,140,0,0.15)", line: {{ width: 0 }}, layer: "below" }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 50, y1: 50, line: {{ color: "#4F46E5", width: 1, dash: "dot" }} }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 70, y1: 70, line: {{ color: "#4F46E5", width: 1, dash: "dot" }} }},
        {{ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 90, y1: 90, line: {{ color: "#FF8C00", width: 1.3, dash: "dash" }} }}
      ]
    }}
  ];

  let initialized = false;
  let lastRenderedTs = null;
  let expandedIdx = null;

  function buildLayout(spec) {{
    return {{
      margin: {{ l: 44, r: 10, t: 8, b: 32 }},
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(5,10,20,0.65)",
      font: {{ family: "Montserrat, sans-serif", color: "#CBD5E1", size: 10 }},
      hovermode: "x unified",
      showlegend: false,
      shapes: spec.shapes,
      xaxis: {{
        tickformat: "%H:%M:%S",
        nticks: 4,
        automargin: false,
        fixedrange: true,
        showgrid: true,
        gridcolor: "rgba(148,163,184,0.13)",
        linecolor: "rgba(148,163,184,0.28)",
        tickfont: {{ color: "#A5B4FC", size: 9 }}
      }},
      yaxis: {{
        title: {{ text: spec.unit, font: {{ size: 10, color: "#94A3B8" }} }},
        range: spec.yRange,
        automargin: false,
        fixedrange: true,
        showgrid: true,
        gridcolor: "rgba(148,163,184,0.13)",
        linecolor: "rgba(148,163,184,0.28)",
        tickfont: {{ color: "#CBD5E1", size: 9 }}
      }}
    }};
  }}

  function resizeAllPlots() {{
    SPECS.forEach((_, idx) => {{
      const el = document.getElementById("plot_" + idx);
      if (el && el.offsetParent !== null) {{
        Plotly.Plots.resize(el);
      }}
    }});
  }}

  window.toggleExpand = async function(idx) {{
    const card = document.getElementById("card_" + idx);
    if (document.fullscreenElement === card) {{
      await document.exitFullscreen();
      return;
    }}
    if (card.requestFullscreen) {{
      try {{
        await card.requestFullscreen();
        setTimeout(() => Plotly.Plots.resize(document.getElementById("plot_" + idx)), 80);
        return;
      }} catch (e) {{
        // Если полноэкранный режим запрещён политикой iframe, разворачиваем внутри сетки
      }}
    }}
    if (expandedIdx === idx) {{
      expandedIdx = null;
      SPECS.forEach((_, i) => {{
        const c = document.getElementById("card_" + i);
        c.classList.remove("is-expanded", "is-hidden");
      }});
    }} else {{
      expandedIdx = idx;
      SPECS.forEach((_, i) => {{
        const c = document.getElementById("card_" + i);
        if (i === idx) {{
          c.classList.add("is-expanded");
          c.classList.remove("is-hidden");
        }} else {{
          c.classList.add("is-hidden");
          c.classList.remove("is-expanded");
        }}
      }});
    }}
    setTimeout(resizeAllPlots, 50);
  }};

  document.addEventListener("fullscreenchange", () => {{
    setTimeout(resizeAllPlots, 80);
  }});
  window.addEventListener("resize", resizeAllPlots);

  async function refreshCharts() {{
    try {{
      const resp = await fetch(API_URL, {{ cache: "no-store" }});
      if (!resp.ok) return;
      const payload = await resp.json();
      const ts = payload.timestamps;
      if (!ts || !ts.length) return;

      const newestTs = ts[ts.length - 1];
      if (initialized && newestTs === lastRenderedTs) {{
        return;
      }}
      lastRenderedTs = newestTs;

      SPECS.forEach((spec, idx) => {{
        const vals = payload.series[spec.key];
        const lastVal = vals[vals.length - 1];
        const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
        const statsEl = document.getElementById("stats_" + idx);
        if (statsEl) {{
          statsEl.textContent = "ср. " + avg.toFixed(1) + " " + spec.unit;
        }}

        const el = document.getElementById("plot_" + idx);
        if (!initialized) {{
          const traces = [
            {{
              x: ts,
              y: vals,
              type: "scatter",
              mode: "lines",
              line: {{ color: spec.color, width: 2.3 }},
              hovertemplate: "%{{x|%H:%M:%S}}<br>" + spec.key + ": %{{y:.2f}} " + spec.unit + "<extra></extra>"
            }},
            {{
              x: [newestTs],
              y: [lastVal],
              type: "scatter",
              mode: "markers",
              marker: {{ size: 8, color: spec.color, line: {{ width: 1.5, color: "#FFFFFF" }} }},
              hoverinfo: "skip"
            }}
          ];
          Plotly.newPlot(el, traces, buildLayout(spec), {{ displayModeBar: false, responsive: true }});
        }} else {{
          Plotly.restyle(el, {{ x: [ts, [newestTs]], y: [vals, [lastVal]] }}, [0, 1]);
        }}
      }});

      initialized = true;
    }} catch (err) {{
      // Тихо пропускаем временную ошибку сети и ждём следующий тик
    }}
  }}

  refreshCharts();
  setInterval(refreshCharts, 1400);
}})();
</script>
</body>
</html>
"""
    components.html(html_doc, height=420)


# =============================================================================
# 5. ФРАГМЕНТЫ KPI И СТАТУСА (ОБНОВЛЯЮТСЯ ОТДЕЛЬНО ОТ ГРАФИКОВ)
# =============================================================================

def _render_kpi_body() -> None:
    snap = engine.get_snapshot()
    monitoring_data = snap["data"]
    status = snap["status"]
    sc = snap["scenario_state"]
    live_on = snap["live_enabled"]
    phys = status["physics"]
    latest = monitoring_data.iloc[-1]

    flow_label = "ЛАЙВ (фон активен, обновление 2 сек)" if live_on else "ПАУЗА (фоновая запись остановлена)"
    st.caption(
        f"Поток: {flow_label}  |  Сценарий: {sc['title']} ({sc['profile_label']}, шаг #{sc['tick']})  |  "
        f"Последняя точка в БД: {pd.Timestamp(latest['Время']):%d.%m.%Y %H:%M:%S}"
    )

    metric_cols = st.columns(4, gap="medium")
    metric_cols[0].metric(
        "Ток нагрузки",
        f"{latest['Ток']:.1f} А",
        f"λ_I = {phys['lambda_i']:+.2f} А/шаг",
        delta_color="off",
    )
    metric_cols[1].metric(
        "Напряжение сети",
        f"{latest['Напряжение']:.1f} В",
        f"ожид. {phys['u_expected']:.1f} В",
        delta_color="off",
    )
    metric_cols[2].metric(
        "Температура",
        f"{latest['Температура']:.1f} °C",
        f"ΔT = {phys['thermal_residual']:+.1f} °C · λ_T = {phys['lambda_t']:+.2f}",
        delta_color="off",
    )
    ai_badge = {"normal": "НОРМА", "warning": "ПРЕДУПРЕЖДЕНИЕ", "critical": "АВАРИЯ"}[status["level"]]
    metric_cols[3].metric(
        "AI Core (БД)",
        ai_badge,
        f"score {status['ai_score']:.3f} · S = {phys['power_kva']:.2f} кВА",
        delta_color="off",
    )


def _render_status_body() -> None:
    snap = engine.get_snapshot()
    status = snap["status"]
    sc = snap["scenario_state"]
    override = snap["override"]
    phys = status["physics"]

    st.markdown(
        '<div class="section-heading" style="margin-top:0.8rem;">Состояние системы и действия</div>',
        unsafe_allow_html=True,
    )
    status_col, action_col = st.columns([1.15, 1.0], gap="large")
    reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in status["reasons"])

    with status_col:
        st.markdown('<div class="section-heading">Статус ИИ-анализа и предупреждений</div>', unsafe_allow_html=True)
        if status["level"] == "critical":
            st.markdown(
                f"""
                <div class="emergency-alert">
                    <strong>КРИТИЧЕСКАЯ СИТУАЦИЯ · ТРЕБУЕТСЯ ВМЕШАТЕЛЬСТВО</strong>
                    <p>{html.escape(status['recommendation'])}</p>
                </div>
                <div class="glass-card">
                    <h4>Зафиксированные факторы</h4>
                    <ul>{reasons_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif status["level"] == "warning":
            st.markdown(
                f"""
                <div style="border:1.5px solid #FF8C00;border-radius:13px;padding:0.9rem 1.05rem;
                            background:linear-gradient(120deg,rgba(78,42,8,0.92),rgba(28,17,7,0.96));
                            box-shadow:0 0 14px rgba(255,140,0,0.38);margin-bottom:0.65rem;">
                    <strong style="color:#FFD28A;">РАННЕЕ ПРЕДУПРЕЖДЕНИЕ · АНОМАЛЬНАЯ ДИНАМИКА / ТРЕНД</strong>
                    <p style="color:#FFE7C2;margin:0.35rem 0 0;font-size:0.82rem;">{html.escape(status['recommendation'])}</p>
                </div>
                <div class="glass-card">
                    <h4>Причины предупреждения (AI Core + физика)</h4>
                    <ul>{reasons_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.success("Штатный режим: параметры, тепловая физика и λ-динамика в норме.")
            st.markdown(
                f"""
                <div class="glass-card">
                    <h4>Телеметрия и физика</h4>
                    <p>Полная мощность: <strong>{phys['power_kva']:.2f} кВА</strong> · Ожидаемая T(I): <strong>{phys['t_expected']:.1f} °C</strong> (ΔT = {phys['thermal_residual']:+.1f} °C)</p>
                    <p>Оценка IsolationForest: <strong>{status['ai_score']:.3f}</strong> · λ_I = {phys['lambda_i']:+.2f} А/шаг · λ_T = {phys['lambda_t']:+.2f} °C/шаг</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with action_col:
        st.markdown('<div class="section-heading">Панель действий</div>', unsafe_allow_html=True)
        if status["level"] == "critical" and not override:
            st.markdown(
                """
                <div class="glass-card">
                    <h4>Автоматическая реакция · симуляция</h4>
                    <p>Критическое состояние: система рекомендует изолировать аварийный участок и задействовать резервную линию питания.</p>
                    <p style="color:#FCA5A5;">Демо-режим: реальные выключатели и линии не затрагиваются.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("ОТМЕНИТЬ АВТО-ДЕЙСТВИЕ", key="override_action", width="stretch"):
                engine.set_override(True)
                add_event(
                    st.session_state.facility,
                    "Автоматический сценарий приостановлен",
                    "Информация",
                    "—",
                    "Пользователь включил безопасный демонстрационный режим.",
                )
                st.rerun()
        elif override:
            st.info("Режим: Безопасный минимум")
            st.markdown(
                '<div class="glass-card"><p>Автоматический сценарий приостановлен пользователем. Поток данных и диагностика продолжаются.</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Снять блокировку", key="release_override", width="stretch"):
                engine.set_override(False)
                add_event(
                    st.session_state.facility,
                    "Блокировка сценария снята",
                    "Информация",
                    "—",
                    "Пользователь вернул демонстрационный сценарий в исходный режим управления.",
                )
                st.rerun()
        elif status["level"] == "warning":
            st.markdown(
                """
                <div class="glass-card">
                    <h4>Превентивная готовность</h4>
                    <p>Система переведена в режим повышенного контроля до наступления аварии: проверяется доступность резервных ветвей и формируется уведомление инженеру.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Вернуть штатный режим", key="quick_reset_from_warning", width="stretch"):
                engine.set_scenario("normal")
                st.rerun()
        else:
            st.markdown(
                f'<div class="glass-card"><h4>Ожидание события</h4><p>Активный профиль: <strong>{html.escape(sc["title"])}</strong>. Выберите сценарий сбоя или включите «Ручной ввод», чтобы управлять параметрами на живых графиках.</p></div>',
                unsafe_allow_html=True,
            )


@st.fragment(run_every=2)
def _live_kpi_fragment() -> None:
    _render_kpi_body()


@st.fragment(run_every=2)
def _live_status_fragment() -> None:
    _render_status_body()


# =============================================================================
# 6. ВКЛАДКА «МОНИТОРИНГ»
# =============================================================================

if main_page == "Мониторинг":
    st.markdown('<div class="section-heading">Панель управления потоком и сценариями</div>', unsafe_allow_html=True)
    snap = engine.get_snapshot()
    live_enabled = snap["live_enabled"]
    current_mode = snap["scenario_state"]["mode"]

    control_row = st.columns([1.8, 1.0, 0.9, 1.15], vertical_alignment="bottom")
    with control_row[0]:
        selected_facility = st.selectbox(
            "Контролируемый объект",
            FACILITIES,
            index=FACILITIES.index(st.session_state.facility),
            key="monitor_facility_select",
        )
        if selected_facility != st.session_state.facility:
            st.session_state.facility = selected_facility
            engine.set_facility(selected_facility)
            st.rerun()
    with control_row[1]:
        toggle_label = "⏸ Пауза потока" if live_enabled else "▶ Запустить лайв"
        if st.button(toggle_label, key="toggle_live_stream", width="stretch"):
            engine.set_live_enabled(not live_enabled)
            st.rerun()
    with control_row[2]:
        if st.button("⏭ +1 шаг", key="manual_next_step", width="stretch", disabled=live_enabled):
            engine.step_once()
            st.rerun()
    with control_row[3]:
        if st.button("↻ Переобучить ИИ на БД", key="retrain_ai_from_db", width="stretch"):
            engine.retrain_model()
            add_event(
                st.session_state.facility,
                "Модель ИИ переобучена",
                "Информация",
                "БД telemetry",
                "IsolationForest переобучен на актуальной истории телеметрии из SQLite.",
            )
            st.toast("Модель ИИ переобучена по актуальным данным БД.")

    st.caption("Режим работы и сценарии (выбор автоматического режима блокирует ручные ползунки):")
    scenario_cols = st.columns(6, gap="small")
    scenario_buttons = [
        ("normal", "🟢 Штатный"),
        ("overload", "⚡ Перегрузка"),
        ("overheat", "🌡 Перегрев"),
        ("leakage", "🔌 Утечка"),
        ("voltage_fault", "📉 Сбой сети"),
        ("manual", "🎛 Ручной ввод"),
    ]
    for col, (mode_key, btn_label) in zip(scenario_cols, scenario_buttons):
        with col:
            if st.button(btn_label, key=f"scenario_btn_{mode_key}", width="stretch"):
                engine.set_scenario(mode_key)
                st.rerun()

    # Ручное задание целевых значений в лайве (активно только в режиме «Ручной ввод»)
    is_manual = current_mode == "manual"
    targets = snap["manual_targets"]
    manual_cols = st.columns(3, gap="medium")
    with manual_cols[0]:
        manual_i = st.slider(
            "Целевой ток, А",
            0.0,
            100.0,
            float(targets["current"]),
            0.5,
            key="live_manual_i",
            disabled=not is_manual,
        )
    with manual_cols[1]:
        manual_u = st.slider(
            "Целевое напряжение, В",
            300.0,
            450.0,
            float(targets["voltage"]),
            1.0,
            key="live_manual_u",
            disabled=not is_manual,
        )
    with manual_cols[2]:
        manual_t = st.slider(
            "Целевая температура, °C",
            0.0,
            150.0,
            float(targets["temperature"]),
            0.5,
            key="live_manual_t",
            disabled=not is_manual,
        )

    if is_manual:
        engine.set_manual_targets(manual_i, manual_u, manual_t)
        st.caption(
            f"Ручной режим активен: графики плавно стремятся к I = {manual_i:.1f} А, U = {manual_u:.0f} В, T = {manual_t:.1f} °C."
        )
    else:
        st.caption("Ручные ползунки заблокированы, так как активен автоматический режим. Нажмите «🎛 Ручной ввод», чтобы разблокировать.")

    # Верхние KPI
    if live_enabled:
        _live_kpi_fragment()
    else:
        _render_kpi_body()

    # Живые графики (вне фрагментов: обновляются через Plotly.restyle без мерцания!)
    st.markdown(
        '<div class="section-heading" style="margin-top:1.15rem;">Графики электротехнических параметров (Live)</div>',
        unsafe_allow_html=True,
    )
    _render_live_charts_panel(snap["api_port"])

    # Нижние карточки ИИ и действий
    if live_enabled:
        _live_status_fragment()
    else:
        _render_status_body()

    st.markdown('<div class="section-heading" style="margin-top:1.4rem;">Архитектура обработки данных</div>', unsafe_allow_html=True)
    architecture_columns = st.columns(4, gap="medium")
    architecture = [
        ("01 · IoT", "Фоновый генератор телеметрии: ток, напряжение, температура (работает непрерывно)."),
        ("02 · Pipeline", "Запись в SQLite (WAL) и локальный JSON-поток без остановки при смене вкладок."),
        ("03 · AI Core", "IsolationForest (обучен на БД) + физика Джоуля–Ленца/Ома + λ-оценка скорости."),
        ("04 · UI", "Живые графики через Plotly.restyle без мерцания, 3-уровневое предупреждение и 3D-осмотр."),
    ]
    for col, (heading, description) in zip(architecture_columns, architecture):
        with col:
            st.markdown(
                f'<div class="glass-card"><h4>{html.escape(heading)}</h4><p>{html.escape(description)}</p></div>',
                unsafe_allow_html=True,
            )


# =============================================================================
# 7. ВКЛАДКА «СИМУЛЯТОР» (РУДИМЕНТ — ОСТАВЛЕНА ВРЕМЕННО)
# =============================================================================

if main_page == "Симулятор":
    st.markdown('<div class="section-heading">Проверка параметров через AI Core</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="glass-card"><p>Временный рудиментарный раздел точечной проверки. Интерактивное ручное задание значений с плавным изменением на живых графиках уже доступно во вкладке <strong>«Мониторинг» → «🎛 Ручной ввод»</strong>.</p></div>',
        unsafe_allow_html=True,
    )

    sim_columns = st.columns(3, gap="large")
    with sim_columns[0]:
        simulator_current = st.slider("Ток нагрузки, А", 0, 100, 15, 1, key="sim_current")
    with sim_columns[1]:
        simulator_voltage = st.slider("Напряжение сети, В", 300, 450, 380, 1, key="sim_voltage")
    with sim_columns[2]:
        simulator_temperature = st.slider("Температура оборудования, °C", 0, 150, 60, 1, key="sim_temperature")

    check_col, check_info = st.columns([1, 2], vertical_alignment="center")
    with check_col:
        run_check = st.button("Проверить параметры через ИИ", key="run_ai_check", width="stretch")
    with check_info:
        st.caption(
            f"Проверяемая комбинация: I = {simulator_current} А · U = {simulator_voltage} В · T = {simulator_temperature} °C"
        )

    if run_check:
        prediction, score, physics = classify_simulator_point(
            simulator_current,
            simulator_voltage,
            simulator_temperature,
            facility=st.session_state.facility,
        )
        critical = (
            simulator_current > CURRENT_CRITICAL_A
            or simulator_temperature >= TEMPERATURE_CRITICAL_C
            or simulator_voltage < 355
            or simulator_voltage > 405
        )
        warning = (
            simulator_current > CURRENT_WARNING_A
            or simulator_temperature > TEMPERATURE_WARNING_C
            or simulator_voltage < VOLTAGE_LOW_V
            or simulator_voltage > VOLTAGE_HIGH_V
        )
        st.session_state.simulator_result = {
            "critical": critical,
            "warning": warning,
            "prediction": prediction,
            "score": score,
            "current": simulator_current,
            "voltage": simulator_voltage,
            "temperature": simulator_temperature,
            "physics": physics,
        }

    if st.session_state.simulator_result is not None:
        result = st.session_state.simulator_result
        phys = result["physics"]
        if result["critical"]:
            st.markdown(
                "<div class='emergency-alert'><strong>КРИТИЧЕСКОЕ ОТКЛОНЕНИЕ</strong><p>Один или несколько параметров вышли за демонстрационные критические пороги.</p></div>",
                unsafe_allow_html=True,
            )
        elif result["warning"] or result["prediction"] == -1:
            st.warning("Обнаружено отклонение от физического профиля (включая тепловую невязку). Рекомендуется проверить состояние оборудования.")
        else:
            st.success("В пределах демонстрационного профиля. Статистическая модель и физика в норме.")

        result_cols = st.columns(4)
        result_cols[0].metric("Ток", f"{result['current']} А", f"S = {phys['power_kva']:.2f} кВА", delta_color="off")
        result_cols[1].metric("Напряжение", f"{result['voltage']} В", f"ожид. {phys['u_expected']:.1f} В", delta_color="off")
        result_cols[2].metric("Температура", f"{result['temperature']} °C", f"невязка {phys['thermal_residual']:+.1f} °C", delta_color="off")
        result_cols[3].metric("IsolationForest (БД)", "Аномалия" if result["prediction"] == -1 else "Норма", f"score {result['score']:.4f}", delta_color="off")
    else:
        st.info("Задайте параметры и нажмите «Проверить параметры через ИИ».")


# =============================================================================
# 8. ВКЛАДКА «АРХИВ И ОБСЛУЖИВАНИЕ»
# =============================================================================

if main_page == "Архив и обслуживание":
    st.markdown('<div class="section-heading">Архив измерений и техническая история</div>', unsafe_allow_html=True)
    st.caption("Оперативный график мониторинга ограничен последними 365 днями. Более старые данные, когда они накопятся, переносятся в отдельную архивную таблицу и доступны здесь.")

    archive_section = st.radio(
        "Разделы архива",
        ["История измерений", "История ремонтов", "Замена оборудования", "Журнал событий"],
        horizontal=True,
        key="archive_section",
        label_visibility="collapsed",
    )

    if archive_section == "История измерений":
        filters = st.columns(4, gap="medium")
        with filters[0]:
            archive_facility = st.selectbox("Объект", FACILITIES, key="archive_facility")
        with filters[1]:
            archive_parameter = st.selectbox("Параметр", list(PARAMETERS.keys()), key="archive_parameter")
        with filters[2]:
            archive_start = st.date_input(
                "Дата начала",
                value=date.today() - timedelta(days=30),
                min_value=date.today() - timedelta(days=365 * 5),
                max_value=date.today(),
                key="archive_start_date",
            )
        with filters[3]:
            archive_end = st.date_input(
                "Дата окончания",
                value=date.today(),
                min_value=date.today() - timedelta(days=365 * 5),
                max_value=date.today(),
                key="archive_end_date",
            )

        if archive_start > archive_end:
            st.warning("Дата начала не может быть позже даты окончания.")
            archive_data = pd.DataFrame(columns=["Время", "Ток", "Напряжение", "Температура"])
        else:
            archive_data = read_telemetry(
                archive_facility,
                datetime.combine(archive_start, datetime.min.time()),
                datetime.combine(archive_end, datetime.max.time().replace(microsecond=0)),
                include_long_archive=True,
            )

        if archive_data.empty:
            st.info("За выбранный период записи не найдены. Для демонстрации доступны синтетические данные примерно за последний год.")
        else:
            archive_fig = make_history_chart(
                archive_data,
                archive_parameter,
                f"{archive_facility} · {archive_start:%d.%m.%Y} — {archive_end:%d.%m.%Y}",
            )
            st.plotly_chart(
                archive_fig,
                width="stretch",
                config={"displayModeBar": True, "displaylogo": False, "scrollZoom": False},
                key="long_term_archive_chart",
            )
            summary_cols = st.columns(4)
            values = archive_data[archive_parameter]
            meta = PARAMETERS[archive_parameter]
            summary_cols[0].metric("Количество точек", f"{len(values):,}".replace(",", " "))
            summary_cols[1].metric("Минимум", f"{values.min():.2f} {meta['unit']}")
            summary_cols[2].metric("Среднее", f"{values.mean():.2f} {meta['unit']}")
            summary_cols[3].metric("Максимум", f"{values.max():.2f} {meta['unit']}")
            export_frame = archive_data[["Время", archive_parameter]].copy()
            export_frame["Время"] = export_frame["Время"].dt.strftime("%Y-%m-%d %H:%M:%S")
            export_frame = export_frame.rename(columns={archive_parameter: f"{archive_parameter}, {meta['unit']}"})
            st.download_button(
                "Скачать выбранный период (CSV)",
                data=export_frame.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"archive_{archive_parameter.lower()}_{archive_start}_{archive_end}.csv",
                mime="text/csv",
                key="download_archive_csv",
            )

    if archive_section == "История ремонтов":
        st.markdown('<div class="section-heading">Журнал ремонтных работ</div>', unsafe_allow_html=True)
        repairs = read_repairs()
        if repairs.empty:
            st.info("Записей о ремонте пока нет. Ниже можно добавить первую запись. Все записи сохраняются в локальной базе данных приложения.")
        else:
            st.dataframe(repairs, hide_index=True, width="stretch", height=260)

        with st.expander("Добавить запись о ремонте", expanded=repairs.empty):
            with st.form("add_repair_form", clear_on_submit=True):
                repair_cols = st.columns(2)
                repair_facility = repair_cols[0].selectbox("Объект", FACILITIES, key="repair_facility_input")
                repair_date = repair_cols[1].date_input("Дата ремонта", value=date.today(), key="repair_date_input")
                equipment_name = st.text_input("Наименование оборудования", placeholder="Например, контактное соединение К-01")
                reason = st.text_input("Причина ремонта", placeholder="Причина или выявленный дефект")
                work_done = st.text_area("Выполненные работы", placeholder="Кратко опишите выполненные работы")
                engineer = st.text_input("Ответственный инженер", placeholder="ФИО или табельный идентификатор")
                result = st.text_input("Результат проверки", placeholder="Например, контрольные параметры в норме")
                save_repair = st.form_submit_button("Сохранить запись о ремонте", width="stretch")
                if save_repair:
                    if not all([equipment_name.strip(), reason.strip(), work_done.strip(), engineer.strip(), result.strip()]):
                        st.warning("Заполните все поля записи о ремонте.")
                    else:
                        insert_repair(
                            repair_facility,
                            repair_date,
                            equipment_name.strip(),
                            reason.strip(),
                            work_done.strip(),
                            engineer.strip(),
                            result.strip(),
                        )
                        add_event(
                            repair_facility,
                            "Добавлена запись о ремонте",
                            "Информация",
                            "—",
                            f"Оборудование: {equipment_name.strip()}. Ответственный: {engineer.strip()}.",
                        )
                        st.success("Запись о ремонте сохранена.")
                        st.rerun()

    if archive_section == "Замена оборудования":
        st.markdown('<div class="section-heading">Реестр оборудования и планирование замены</div>', unsafe_allow_html=True)
        equipment_data = read_equipment()
        if equipment_data.empty:
            st.info("Реестр пока пуст. Добавьте оборудование по данным его паспорта: производителя, модель, заводской номер, дату установки, срок службы и контакты производителя.")
        else:
            display_equipment = equipment_data.copy()
            display_equipment["Плановая замена"] = display_equipment.apply(
                lambda row: (
                    (pd.to_datetime(row["Дата установки"]) + pd.DateOffset(years=int(row["Срок эксплуатации, лет"]))).date().isoformat()
                    if row["Дата установки"] and int(row["Срок эксплуатации, лет"]) > 0
                    else "Не рассчитана"
                ),
                axis=1,
            )
            st.dataframe(display_equipment, hide_index=True, width="stretch", height=270)

        with st.expander("Добавить оборудование в реестр", expanded=equipment_data.empty):
            with st.form("add_equipment_form", clear_on_submit=True):
                equipment_facility = st.selectbox("Объект установки", FACILITIES, key="equipment_facility_input")
                equipment_name_input = st.text_input("Наименование оборудования", placeholder="Например, силовой трансформатор")
                equip_cols = st.columns(2)
                manufacturer = equip_cols[0].text_input("Производитель", placeholder="Название предприятия")
                model = equip_cols[1].text_input("Модель", placeholder="Марка / модель")
                serial_number = st.text_input("Заводской номер", placeholder="Номер с заводской таблички")
                date_and_life = st.columns(2)
                install_date = date_and_life[0].date_input("Дата установки / замены", value=date.today(), key="equipment_install_date")
                service_life_years = date_and_life[1].number_input("Срок эксплуатации, лет", min_value=1, max_value=100, value=25, step=1)
                manufacturer_contact = st.text_input("Контакты производителя", placeholder="Телефон, e-mail или официальный сайт")
                equipment_notes = st.text_area("Примечание", placeholder="Паспортные данные, гарантия, особенности обслуживания")
                save_equipment = st.form_submit_button("Сохранить оборудование", width="stretch")
                if save_equipment:
                    if not all([equipment_name_input.strip(), manufacturer.strip(), model.strip(), serial_number.strip(), manufacturer_contact.strip()]):
                        st.warning("Заполните наименование, производителя, модель, заводской номер и контакты производителя.")
                    else:
                        insert_equipment(
                            equipment_facility,
                            equipment_name_input.strip(),
                            manufacturer.strip(),
                            model.strip(),
                            serial_number.strip(),
                            install_date,
                            int(service_life_years),
                            manufacturer_contact.strip(),
                            equipment_notes.strip(),
                        )
                        add_event(
                            equipment_facility,
                            "Добавлено оборудование",
                            "Информация",
                            "—",
                            f"В реестр добавлено оборудование: {equipment_name_input.strip()}.",
                        )
                        st.success("Оборудование добавлено в реестр.")
                        st.rerun()

    if archive_section == "Журнал событий":
        st.markdown('<div class="section-heading">Журнал событий системы</div>', unsafe_allow_html=True)
        event_facility = st.selectbox("Фильтр по объекту", ["Все объекты"] + FACILITIES, key="events_facility_filter")
        event_data = read_events(None if event_facility == "Все объекты" else event_facility, limit=1000)
        if event_data.empty:
            st.info("Событий пока нет.")
        else:
            st.dataframe(event_data, hide_index=True, width="stretch", height=420)
            st.download_button(
                "Скачать журнал событий (CSV)",
                data=event_data.to_csv(index=False).encode("utf-8-sig"),
                file_name="substation_events.csv",
                mime="text/csv",
                key="download_events_csv",
            )


# =============================================================================
# 9. ВКЛАДКА «3D-ОСМОТР»
# =============================================================================

if main_page == "3D-осмотр":
    selected_fac = st.selectbox(
        "Контролируемый объект",
        FACILITIES,
        index=FACILITIES.index(st.session_state.facility),
        key="pano_facility_select",
    )
    if selected_fac != st.session_state.facility:
        st.session_state.facility = selected_fac
        engine.set_facility(selected_fac)
        st.rerun()
    render_panorama_page(st.session_state.facility)


# =============================================================================
# 10. ВКЛАДКА «ДОКУМЕНТАЦИЯ»
# =============================================================================

if main_page == "Документация":
    st.markdown('<div class="section-heading">Документация проектируемой системы</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="small-muted">Справочные материалы объединяют требования, роли пользователей, основные понятия и правила безопасной работы с демонстрационной платформой.</p>',
        unsafe_allow_html=True,
    )

    docs_col1, docs_col2, docs_col3 = st.columns([1.35, 1.0, 1.0], gap="large")

    with docs_col1:
        with st.container(key="docs-requirements-card"):
            st.markdown(
                '<div class="doc-card-symbol">▤</div><div class="doc-card-title">Требования системы</div><div class="doc-card-desc">Функциональные и нефункциональные требования, сформированные в проектной статье.</div>',
                unsafe_allow_html=True,
            )
            if st.button("Функциональные требования  ·  F-01—F-12", key="open_functional_dialog", width="stretch"):
                show_functional_requirements()
            if st.button("Нефункциональные требования  ·  NF-01—NF-05", key="open_nonfunctional_dialog", width="stretch"):
                show_nonfunctional_requirements()

    with docs_col2:
        with st.container(key="docs-roles-card"):
            st.markdown(
                '<div class="doc-card-symbol">♙</div><div class="doc-card-title">Роли и права доступа</div><div class="doc-card-desc">Обязанности диспетчера и инженера, доступные функции и ограничения.</div>',
                unsafe_allow_html=True,
            )
            if st.button("Открыть роли и обязанности", key="open_roles_dialog", width="stretch"):
                show_roles_dialog()

    with docs_col3:
        with st.container(key="docs-glossary-card"):
            st.markdown(
                '<div class="doc-card-symbol">≡</div><div class="doc-card-title">Термины и правила</div><div class="doc-card-desc">Электротехнические определения, архитектура ИИ-платформы и правила использования.</div>',
                unsafe_allow_html=True,
            )
            if st.button("Открыть справочник", key="open_glossary_dialog", width="stretch"):
                show_glossary_dialog()

    st.markdown('<div class="section-heading" style="margin-top:1.55rem;">Что реализовано в текущем прототипе</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="glass-card">
            <p>В интерфейсе представлены фоновые лайв-измерения тока, напряжения и температуры с физическими взаимосвязями (закон Джоуля–Ленца, закон Ома, тепловая инерция); графики с ориентировочными диапазонами; модель IsolationForest, обучаемая на SQLite и учитывающая λ-динамику; 5 сценариев сбоев и ручное управление уставками; архив измерений; журнал событий; реестр оборудования и история ремонтных работ.</p>
            <p>Историческая телеметрия хранится в локальной базе SQLite (WAL). Оперативный раздел использует данные за последние 365 дней, а устаревающие точки переносятся в долговременную архивную таблицу.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 11. ПОДВАЛ
# =============================================================================

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#64748B;font-size:0.72rem;letter-spacing:0.04em;">'
    'ПОДСТАНЦИЯ АПК · DEMO BUILD<br>'
    '<span style="display:inline-block;margin-top:0.45rem;">'
    'Болтикова Софья Александровна '
    '<span style="color:#A855F7;">●</span> '
    'Комарова Виктория Валерьевна '
    '<span style="color:#A855F7;">●</span> '
    'Костюкевич Никита Сергеевич'
    '</span></div>',
    unsafe_allow_html=True,
)