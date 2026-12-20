from __future__ import annotations

import html
import textwrap
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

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
    append_measurement,
    classify_last_point,
    classify_simulator_point,
    compute_latest_physics,
    create_monitoring_data,
    get_ai_model,
    initialize_database,
    insert_equipment,
    insert_repair,
    is_parameter_anomaly,
    make_history_chart,
    make_html_table,
    make_overview_chart,
    read_equipment,
    read_events,
    read_repairs,
    read_telemetry,
    safe_cell,
)


# =============================================================================
# 1. НАСТРОЙКИ СТРАНИЦЫ, СТИЛИ, БД И СОСТОЯНИЕ СЕССИИ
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

initialize_database()


def initialize_session_state() -> None:
    defaults = {
        "emergency": False,
        "override": False,
        "facility": FACILITIES[0],
        "monitoring_data": None,
        "monitoring_cache_key": None,
        "monitor_seed": 20261125,
        "expanded_parameter": None,
        "detail_parameter_choice": "Ток",
        "detail_period_mode": "Неделя",
        "main_page": "Мониторинг",
        "archive_section": "История измерений",
        "ignore_next_chart_selection": None,
        "chart_reset_token": 0,
        "simulator_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_monitoring_data() -> pd.DataFrame:
    cache_key = (
        bool(st.session_state.emergency),
        st.session_state.facility,
        int(st.session_state.monitor_seed),
    )
    if st.session_state.monitoring_cache_key != cache_key or st.session_state.monitoring_data is None:
        facility_index = FACILITIES.index(st.session_state.facility)
        seed = int(st.session_state.monitor_seed + facility_index * 101 + int(st.session_state.emergency))
        st.session_state.monitoring_data = create_monitoring_data(bool(st.session_state.emergency), seed)
        st.session_state.monitoring_cache_key = cache_key
    return st.session_state.monitoring_data.copy()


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
            <p><strong>Мониторинг</strong> — текущие измерения тока, напряжения и температуры, графики и анализ аномалий.</p>
            <p><strong>Симулятор</strong> — проверка выбранных параметров с помощью демонстрационной модели ИИ.</p>
            <p><strong>Архив и обслуживание</strong> — история измерений, ремонтных работ, оборудования и событий.</p>
            <p><strong>Документация</strong> — системные требования, роли пользователей, термины и правила платформы.</p>
        </div>
        <div class="reference-section">
            <h4>Логика архитектуры</h4>
            <p>Сбор данных IoT → передача данных Pipeline → обработка AI Core → интерфейс диспетчера UI.</p>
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

def navigate_to_archive_history() -> None:
    """Переключает основной раздел и сразу открывает историю измерений."""
    st.session_state.main_page = "Архив и обслуживание"
    st.session_state.archive_section = "История измерений"
    st.session_state.expanded_parameter = None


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
    '<div style="text-align:center;margin:-0.1rem 0 1.0rem;"><span class="status-pill"><span class="status-dot"></span> ДЕМОНСТРАЦИОННАЯ СРЕДА · ДАННЫЕ СИМУЛИРУЮТСЯ</span></div>',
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
# 4. ВКЛАДКА «МОНИТОРИНГ»
# =============================================================================

if main_page == "Мониторинг":
    st.markdown('<div class="section-heading">Панель текущего состояния</div>', unsafe_allow_html=True)
    control_row = st.columns([1.8, 1.0, 1.0, 1.0], vertical_alignment="bottom")
    with control_row[0]:
        selected_facility = st.selectbox(
            "Контролируемый объект",
            FACILITIES,
            index=FACILITIES.index(st.session_state.facility),
            key="monitor_facility_select",
        )
        if selected_facility != st.session_state.facility:
            st.session_state.facility = selected_facility
            st.session_state.monitoring_data = None
            st.session_state.monitoring_cache_key = None
            st.session_state.expanded_parameter = None
            st.rerun()
    with control_row[1]:
        if st.button("Симулировать аварию", key="trigger_emergency", width="stretch"):
            st.session_state.emergency = True
            st.session_state.override = False
            st.session_state.monitor_seed += 1
            st.session_state.monitoring_data = None
            st.session_state.monitoring_cache_key = None
            add_event(
                st.session_state.facility,
                "Аварийный сценарий запущен",
                "Критический",
                "Ток / температура",
                "В учебной симуляции смоделирован рост тока и температуры на последних десяти точках.",
            )
            st.rerun()
    with control_row[2]:
        if st.button("Сбросить сценарий", key="reset_emergency", width="stretch"):
            was_active = bool(st.session_state.emergency)
            st.session_state.emergency = False
            st.session_state.override = False
            st.session_state.monitor_seed += 1
            st.session_state.monitoring_data = None
            st.session_state.monitoring_cache_key = None
            if was_active:
                add_event(
                    st.session_state.facility,
                    "Аварийный сценарий сброшен",
                    "Информация",
                    "—",
                    "Пользователь вернул демонстрацию в условный нормальный режим.",
                )
            st.rerun()
    with control_row[3]:
        if st.button("Обновить показания", key="refresh_measurements", width="stretch"):
            st.session_state.monitor_seed += 1
            st.session_state.monitoring_data = None
            st.session_state.monitoring_cache_key = None
            latest_frame = get_monitoring_data()
            append_measurement(st.session_state.facility, latest_frame.iloc[-1])
            get_ai_model.clear()
            add_event(
                st.session_state.facility,
                "Обновление телеметрии",
                "Информация",
                "Ток / напряжение / температура",
                "В локальную демонстрационную базу добавлена новая точка телеметрии, ИИ-модель обновлена.",
            )
            st.rerun()

    monitoring_data = get_monitoring_data()
    ai_class, ai_score = classify_last_point(monitoring_data, st.session_state.facility)
    physics = compute_latest_physics(monitoring_data)
    latest = monitoring_data.iloc[-1]

    metric_cols = st.columns(4, gap="medium")
    metric_cols[0].metric(
        "Ток нагрузки",
        f"{latest['Ток']:.1f} А",
        "аварийный сценарий" if st.session_state.emergency else "текущий профиль",
        delta_color="off",
    )
    metric_cols[1].metric("Напряжение сети", f"{latest['Напряжение']:.1f} В", "условное измерение", delta_color="off")
    metric_cols[2].metric(
        "Температура",
        f"{latest['Температура']:.1f} °C",
        "перегрев" if latest["Температура"] >= TEMPERATURE_CRITICAL_C else "текущее значение",
        delta_color="off",
    )
    metric_cols[3].metric(
        "AI Core",
        "АНОМАЛИЯ" if ai_class == "аномалия" or st.session_state.emergency else "НОРМА",
        f"оценка {ai_score:.3f}",
        delta_color="off",
    )

    st.caption(
        f"Физика и динамика (AI Core): полная мощность S = {physics['power_kva']:.2f} кВА · "
        f"ожидаемая T(I) = {physics['t_expected']:.1f} °C (невязка ΔT = {physics['thermal_residual']:+.1f} °C) · "
        f"λ_I = {physics['lambda_i']:+.2f} А/шаг · λ_T = {physics['lambda_t']:+.2f} °C/шаг"
    )

    st.markdown(
        '<div class="section-heading" style="margin-top:1.35rem;">Графики электротехнических параметров</div>',
        unsafe_allow_html=True,
    )
    expanded_parameter = st.session_state.expanded_parameter

    if expanded_parameter is None:
        chart_cols = st.columns(3, gap="medium")
        for column, parameter in zip(chart_cols, PARAMETERS.keys()):
            with column:
                chart_event = st.plotly_chart(
                    make_overview_chart(monitoring_data, parameter),
                    width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False},
                    key=f"overview_chart_{parameter}_{st.session_state.chart_reset_token}",
                    on_select="rerun",
                    selection_mode="points",
                )
                try:
                    selected_points = chart_event.selection.point_indices
                except (AttributeError, TypeError):
                    selected_points = []
                ignore_selection = st.session_state.ignore_next_chart_selection == parameter
                if ignore_selection:
                    st.session_state.ignore_next_chart_selection = None
                elif selected_points:
                    st.session_state.expanded_parameter = parameter
                    st.session_state.detail_parameter_choice = parameter
                    st.session_state.detail_parameter_selectbox = parameter
                    st.rerun()
                st.caption("Нажмите на точку графика или кнопку ниже, чтобы открыть подробный анализ.")
                if st.button(
                    f"Подробнее и история · {PARAMETERS[parameter]['symbol']}",
                    key=f"open_detail_{parameter}",
                    width="stretch",
                ):
                    st.session_state.expanded_parameter = parameter
                    st.session_state.detail_parameter_choice = parameter
                    st.session_state.detail_parameter_selectbox = parameter
                    st.rerun()
    else:
        st.markdown(
            f'<div class="section-heading">Подробный анализ параметра · {html.escape(st.session_state.expanded_parameter)}</div>',
            unsafe_allow_html=True,
        )
        detail_controls = st.columns([1.25, 1.35, 2.4, 1.0], vertical_alignment="bottom", gap="medium")
        with detail_controls[0]:
            selected_detail = st.selectbox(
                "Показатель",
                list(PARAMETERS.keys()),
                index=list(PARAMETERS.keys()).index(st.session_state.detail_parameter_choice),
                key="detail_parameter_selectbox",
            )
            st.session_state.detail_parameter_choice = selected_detail
        with detail_controls[1]:
            period_mode = st.radio(
                "Шаг просмотра",
                ["День", "Неделя", "Месяц"],
                horizontal=True,
                key="detail_period_mode",
            )
        with detail_controls[2]:
            cursor_date = st.slider(
                "Перемещение по истории (последние 365 дней)",
                min_value=date.today() - timedelta(days=364),
                max_value=date.today(),
                value=date.today(),
                step=timedelta(days=1),
                format="DD.MM.YYYY",
                key="detail_history_cursor",
            )
        with detail_controls[3]:
            if st.button("← К обзору", key="close_detail", width="stretch"):
                st.session_state.ignore_next_chart_selection = st.session_state.expanded_parameter
                st.session_state.chart_reset_token += 1
                st.session_state.expanded_parameter = None
                st.rerun()

        period_days = {"День": 1, "Неделя": 7, "Месяц": 30}[period_mode]
        period_end = datetime.combine(cursor_date, datetime.max.time().replace(microsecond=0))
        period_start = datetime.combine(cursor_date - timedelta(days=period_days - 1), datetime.min.time())
        year_limit = datetime.combine(date.today() - timedelta(days=364), datetime.min.time())
        if period_start < year_limit:
            period_start = year_limit
        detail_data = read_telemetry(
            st.session_state.facility,
            period_start,
            period_end,
            include_long_archive=False,
        )
        meta = PARAMETERS[selected_detail]
        st.markdown(
            f'<div class="glass-card"><span class="parameter-chip">{meta["symbol"]}</span><strong style="color:#F8FAFC;">{html.escape(selected_detail)} · {meta["unit"]}</strong><p style="margin-top:0.6rem;">Период: {period_start:%d.%m.%Y %H:%M} — {period_end:%d.%m.%Y %H:%M}. Для просмотра данных старше года используйте архив измерений.</p></div>',
            unsafe_allow_html=True,
        )
        detail_figure = make_history_chart(detail_data, selected_detail, f"{period_mode.lower()} · подробный просмотр")
        detail_figure.update_layout(height=650, margin={"l": 34, "r": 28, "t": 64, "b": 50})
        st.plotly_chart(
            detail_figure,
            width="stretch",
            config={"displayModeBar": True, "displaylogo": False, "scrollZoom": False},
            key="expanded_parameter_history_chart",
        )

        if not detail_data.empty:
            anomaly_mask = is_parameter_anomaly(detail_data, selected_detail)
            values = detail_data[selected_detail]
            stat_cols = st.columns(5, gap="medium")
            stat_cols[0].metric("Измерений", f"{len(values):,}".replace(",", " "))
            stat_cols[1].metric("Минимум", f"{values.min():.2f} {meta['unit']}")
            stat_cols[2].metric("Среднее", f"{values.mean():.2f} {meta['unit']}")
            stat_cols[3].metric("Максимум", f"{values.max():.2f} {meta['unit']}")
            stat_cols[4].metric("Отклонений", int(anomaly_mask.sum()))
            anomaly_rows = detail_data.loc[anomaly_mask].tail(15)
            with st.expander("Подробный список точек с отклонениями", expanded=False):
                if anomaly_rows.empty:
                    st.caption("За выбранный период пороговые отклонения не обнаружены.")
                else:
                    view = anomaly_rows[["Время", selected_detail]].copy()
                    view["Время"] = view["Время"].dt.strftime("%d.%m.%Y %H:%M:%S")
                    view = view.rename(columns={"Время": "Дата и время", selected_detail: f"{selected_detail}, {meta['unit']}"})
                    st.dataframe(view, hide_index=True, width="stretch", height=240)
        else:
            st.info("За выбранный период сохранённых точек нет. Попробуйте другую дату или период.")

        st.caption("Пунктирная оранжевая линия — среднее значение. Индиго — ориентировочный рабочий диапазон. Оранжевые маркеры — точки за пределами демонстрационных порогов.")
        with st.container(key="archive-jump"):
            st.button(
                "▣  Архив · история измерений",
                key="open_archive_from_detail",
                width="content",
                on_click=navigate_to_archive_history,
            )

    st.markdown('<div class="section-heading" style="margin-top:1.45rem;">Состояние системы и действия</div>', unsafe_allow_html=True)
    status_col, action_col = st.columns([1.12, 1.0], gap="large")
    with status_col:
        st.markdown('<div class="section-heading">Статус ИИ-анализа</div>', unsafe_allow_html=True)
        if st.session_state.emergency:
            st.markdown(
                """
                <div class="emergency-alert">
                    <strong>КРИТИЧЕСКАЯ СИТУАЦИЯ · АВАРИЙНЫЙ СЦЕНАРИЙ</strong>
                    <p>Смоделированы повышенные значения тока и температуры. Требуется внимание диспетчера.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="glass-card">
                    <h4>Выявленное отклонение</h4>
                    <p>Последние десять точек телеметрии содержат искусственно заданный рост тока и температуры.</p>
                    <p><strong>Рекомендуемая логика концепции:</strong> уведомить диспетчера, проверить состояние контактов и изоляции, сформировать задачу для инженерной службы.</p>
                    <p style="color:#FCA5A5;">Это учебный сценарий, а не реальная оценка вероятности аварии или взрыва.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif ai_class == "аномалия":
            st.warning("ИИ-модель отметила последнее сочетание параметров как статистически нетипичное. Требуется дополнительная проверка.")
            st.caption("IsolationForest сравнивает измерение с синтетическим условно-нормальным профилем.")
        else:
            st.success("Показатели находятся в пределах текущего демонстрационного профиля.")
            st.caption("Последняя точка не классифицирована IsolationForest как аномальная.")

    with action_col:
        st.markdown('<div class="section-heading">Панель действий</div>', unsafe_allow_html=True)
        if st.session_state.emergency and not st.session_state.override:
            st.markdown(
                """
                <div class="glass-card">
                    <h4>Автоматическая реакция · симуляция</h4>
                    <p>В рамках концепции система формирует уведомление и рекомендует проверить аварийный участок и доступность резервного маршрута.</p>
                    <p style="color:#FCA5A5;">Физические выключатели и реальные линии не затрагиваются.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("ОТМЕНИТЬ АВТО-ДЕЙСТВИЕ", key="override_action", width="stretch"):
                st.session_state.override = True
                add_event(
                    st.session_state.facility,
                    "Автоматический сценарий приостановлен",
                    "Информация",
                    "—",
                    "Пользователь включил безопасный демонстрационный режим.",
                )
                st.rerun()
        elif st.session_state.override:
            st.info("Режим: Безопасный минимум")
            st.markdown(
                '<div class="glass-card"><p>Автоматический сценарий приостановлен пользователем. Учебные значения продолжают отображаться.</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Снять блокировку", key="release_override", width="stretch"):
                st.session_state.override = False
                add_event(
                    st.session_state.facility,
                    "Блокировка сценария снята",
                    "Информация",
                    "—",
                    "Пользователь вернул демонстрационный сценарий в исходный режим управления.",
                )
                st.rerun()
        else:
            st.markdown(
                '<div class="glass-card"><h4>Ожидание события</h4><p>Система отображает текущий условный профиль и ожидает новых точек данных или запуска аварийного сценария.</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-heading" style="margin-top:1.4rem;">Архитектура обработки данных</div>', unsafe_allow_html=True)
    architecture_columns = st.columns(4, gap="medium")
    architecture = [
        ("01 · IoT", "Датчики тока, напряжения, температуры, изоляции и баланса токов."),
        ("02 · Pipeline", "Передача телеметрии от устройств к серверной части."),
        ("03 · AI Core", "Анализ параметров, обнаружение аномалий и прогнозирование."),
        ("04 · UI", "Графики, статусы, журнал событий и рекомендации диспетчеру."),
    ]
    for col, (heading, description) in zip(architecture_columns, architecture):
        with col:
            st.markdown(
                f'<div class="glass-card"><h4>{html.escape(heading)}</h4><p>{html.escape(description)}</p></div>',
                unsafe_allow_html=True,
            )


# =============================================================================
# 5. ВКЛАДКА «СИМУЛЯТОР»
# =============================================================================

if main_page == "Симулятор":
    st.markdown('<div class="section-heading">Проверка параметров через AI Core</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="glass-card"><p>Измените значения тока, напряжения и температуры. Модель сравнит выбранную комбинацию с синтетическим профилем и покажет демонстрационную оценку. Пороговые значения не являются уставками промышленной защиты.</p></div>',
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
            st.warning(
                "Обнаружено отклонение от физического профиля (включая тепловую невязку). Рекомендуется проверить состояние оборудования.")
        else:
            st.success("В пределах демонстрационного профиля. Статистическая модель и физика в норме.")

        result_cols = st.columns(4)
        result_cols[0].metric("Ток", f"{result['current']} А", f"S = {phys['power_kva']:.2f} кВА", delta_color="off")
        result_cols[1].metric("Напряжение", f"{result['voltage']} В", f"ожид. {phys['u_expected']:.1f} В",
                              delta_color="off")
        result_cols[2].metric("Температура", f"{result['temperature']} °C",
                              f"невязка {phys['thermal_residual']:+.1f} °C", delta_color="off")
        result_cols[3].metric("IsolationForest (БД)", "Аномалия" if result["prediction"] == -1 else "Норма",
                              f"score {result['score']:.4f}", delta_color="off")
    else:
        st.info("Задайте параметры и нажмите «Проверить параметры через ИИ».")

    st.markdown(
        """
        <div class="glass-card">
            <h4>Как интерпретируется результат</h4>
            <p>Температура 50–70 °C приведена в статье как ориентировочный нормальный диапазон для трансформаторного оборудования; нагрев до 90–100 °C и выше рассматривается как возможный признак опасного состояния. Значение тока 10–15 А в статье приведено как пример штатного диапазона, а рост до 50 А — как пример перегрузки или короткого замыкания.</p>
            <p>В симуляторе дополнительно используются условные пороги напряжения и тока, которые нужны для демонстрации интерфейса. Для реального оборудования диапазоны должны устанавливаться по проектной и эксплуатационной документации.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 6. ВКЛАДКА «АРХИВ И ОБСЛУЖИВАНИЕ»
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
# 7. ВКЛАДКА «3D-ОСМОТР»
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
        st.rerun()
    render_panorama_page(st.session_state.facility)


# =============================================================================
# 8. ВКЛАДКА «ДОКУМЕНТАЦИЯ»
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
            <p>В интерфейсе представлены демонстрационные измерения тока, напряжения и температуры; графики с ориентировочными диапазонами и средними значениями; проверка аномалий с помощью IsolationForest; аварийный сценарий; архив измерений; журнал событий; реестр оборудования и история ремонтных работ.</p>
            <p>Историческая телеметрия хранится в локальной базе SQLite. Оперативный раздел использует данные за последние 365 дней, а устаревающие точки переносятся в долговременную архивную таблицу. Сведения о ремонтах и оборудовании сохраняются локально между перезапусками приложения.</p>
            <p>Подключение реальных датчиков IoT, промышленного брокера сообщений, защищенной авторизации, устройств релейной защиты и исполнительных механизмов потребует самостоятельной разработки, интеграции и испытаний.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 9. ПОДВАЛ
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