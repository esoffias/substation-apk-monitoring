from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ПУТИ

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "substation_demo.db"


# КОНСТАНТЫ, ПОРОГИ И ЦВЕТОВАЯ СИСТЕМА


APP_TITLE = "МОНИТОРИНГ ПОДСТАНЦИЙ АПК"
AUTHOR_FULL_NAME = "Софья Александровна Болтикова"
FACILITIES = ["Ферма «Рассвет»"]

COLORS = {
    "background": "#03050A",
    "panel": "#0A0F1D",
    "panel_alt": "#111827",
    "white": "#F8FAFC",
    "indigo": "#4F46E5",
    "orange": "#FF8C00",
    "cyan": "#00F0FF",
    "yellow": "#F59E0B",
    "green": "#22C55E",
    "text": "#E5E7EB",
    "muted": "#94A3B8",
}

# Демонстрационные границы интерфейса. Не уставки реальной защиты.
CURRENT_WARNING_A = 20.0
CURRENT_CRITICAL_A = 40.0
VOLTAGE_LOW_V = 370.0
VOLTAGE_HIGH_V = 390.0
TEMPERATURE_NORMAL_HIGH_C = 70.0
TEMPERATURE_WARNING_C = 70.0
TEMPERATURE_CRITICAL_C = 90.0

PARAMETERS: dict[str, dict[str, Any]] = {
    "Ток": {
        "column": "Ток",
        "db_column": "current_a",
        "symbol": "I",
        "unit": "А",
        "color": "#00F0FF",
        "range": [0, 65],
        "normal": (10, 20),
        "warning": (20, 40),
        "critical": (40, 65),
        "description": "Ток нагрузки",
    },
    "Напряжение": {
        "column": "Напряжение",
        "db_column": "voltage_v",
        "symbol": "U",
        "unit": "В",
        "color": "#9B8CFF",
        "range": [340, 420],
        "normal": (370, 390),
        "warning_low": (355, 370),
        "warning_high": (390, 405),
        "critical_low": (340, 355),
        "critical_high": (405, 420),
        "description": "Напряжение сети",
    },
    "Температура": {
        "column": "Температура",
        "db_column": "temperature_c",
        "symbol": "T",
        "unit": "°C",
        "color": "#FFC266",
        "range": [30, 130],
        "normal": (50, 70),
        "warning": (70, 90),
        "critical": (90, 130),
        "description": "Температура оборудования",
    },
}

# ИКОНКА ПРИЛОЖЕНИЯ (FAVICON)

def create_favicon() -> Image.Image:
    """Создает favicon: буква S, переплетенная с неоновой молнией."""
    size = 128
    base = Image.new("RGBA", (size, size), (3, 5, 10, 255))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle(
        (5, 5, size - 6, size - 6),
        radius=28,
        fill=(8, 15, 29, 255),
        outline=(0, 240, 255, 190),
        width=3,
    )

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 91)
    except OSError:
        try:
            font = ImageFont.truetype("Arial.ttf", 91)
        except OSError:
            font = ImageFont.load_default()

    text = "S"
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    text_x = (size - text_width) / 2 - bbox[0] - 5
    text_y = (size - text_height) / 2 - bbox[1] - 8

    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.text((text_x, text_y), text, font=font, fill=(0, 240, 255, 230))
    bolt = [(83, 12), (59, 57), (77, 57), (43, 116), (55, 73), (39, 73)]
    glow_draw.line(bolt, fill=(0, 240, 255, 255), width=10, joint="curve")
    blurred = glow.filter(ImageFilter.GaussianBlur(9))
    base = Image.alpha_composite(base, blurred)

    foreground = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    foreground_draw = ImageDraw.Draw(foreground)
    foreground_draw.text(
        (text_x, text_y),
        text,
        font=font,
        fill=(226, 252, 255, 255),
        stroke_width=1,
        stroke_fill=(0, 240, 255, 255),
    )
    foreground_draw.line(bolt, fill=(0, 240, 255, 255), width=6, joint="curve")
    foreground_draw.line(bolt, fill=(225, 255, 255, 255), width=2, joint="curve")
    return Image.alpha_composite(base, foreground)


# СОДЕРЖАНИЕ ДОКУМЕНТАЦИИ — ПО СТАТЬЕ

FUNCTIONAL_REQUIREMENTS = [
    (
        "F-01",
        "Контроль целостности изоляции",
        "Система должна анализировать емкостные изменения (частичные разряды) в контрольных слоях многослойной изоляции и фиксировать их исчезновение для раннего обнаружения повреждения внутренних слоев.",
    ),
    (
        "F-02",
        "Прогнозирование остаточного ресурса",
        "ИИ-модуль должен анализировать скорость изменения параметров (температуры, состояния изоляции) и прогнозировать остаточный ресурс оборудования, формируя трехуровневые статусы оповещения: желтый — замену необходимо провести в течение 60 дней; оранжевый — в течение 30 дней; красный — требуется немедленное вмешательство.",
    ),
    (
        "F-03",
        "Контроль теплового состояния контактов",
        "Система должна фиксировать отклонения температуры контактных соединений от эталонных значений. При критическом отклонении ИИ должен формировать сигнал о риске короткого замыкания.",
    ),
    (
        "F-04",
        "Динамическая балансировка нагрузки",
        "ИИ-модуль должен анализировать номиналы подключенных потребителей. При перегрузке система должна рассчитывать альтернативные маршруты и автоматически перенаправлять потоки электроэнергии по свободным ветвям сети.",
    ),
    (
        "F-05",
        "Дифференциальная защита от утечек",
        "Контроллеры должны непрерывно сравнивать входящие и выходящие значения токов. При фиксации паразитных токов (включая контур заземления и смежные компоненты) система должна автоматически изолировать аварийный участок.",
    ),
    (
        "F-06",
        "Прогнозирование микро-утечек",
        "ИИ-модуль должен анализировать динамику изменения микро-утечек и уведомлять диспетчера о расчетном времени срабатывания аппаратной защиты для планирования ремонтных работ.",
    ),
    (
        "F-07",
        "Защита от механических воздействий",
        "При фиксации механического воздействия (обрыв, падение посторонних предметов) система должна ограничивать подачу тока или перенаправлять его по резервным (подземным) линиям.",
    ),
    (
        "F-08",
        "Бесконтактная диагностика",
        "Система должна обрабатывать данные от портативных диагностических комплексов (сканеров) сотрудников для бесконтактного считывания параметров теплового/магнитного поля и формирования заключения о техническом состоянии оборудования.",
    ),
    (
        "F-09",
        "Взаимное резервирование датчиков",
        "Датчики должны передавать данные смежным узлам. При выходе из строя одного элемента соседние датчики должны фиксировать аномалии и передавать сигнал тревоги.",
    ),
    (
        "F-10",
        "Мониторинг биообъектов (животных)",
        "Система должна собирать данные о физиологических показателях животных (температура тела, двигательная активность) с помощью носимых устройств и сравнивать их с индивидуальной нормой.",
    ),
    (
        "F-11",
        "Анализ состояния поголовья",
        "ИИ-модуль при выявлении отклонений физиологических показателей у большинства животных должен формировать сигнал об аварии в системе жизнеобеспечения (отключение вентиляции/отопления). При отклонениях у единиц — продолжать мониторинг.",
    ),
    (
        "F-12",
        "Управление резервным энергоснабжением",
        "При критической аварии ИИ-система должна анализировать данные датчиков окружающей среды (анемометр, люксметр, расходомер) и прогноз погоды. На основе анализа система должна подключать наиболее эффективный альтернативный источник энергии (ветрогенератор, солнечные панели, микроГЭС или биогазовую установку) для поддержания систем жизнеобеспечения АПК.",
    ),
]

NON_FUNCTIONAL_REQUIREMENTS = [
    ("NF-01", "Быстродействие", "Время отклика системы при расчете аномалии и выявлении утечки не должно превышать 3 секунд."),
    ("NF-02", "Надежность (доступность)", "Система должна быть доступна 99,9% времени (без учета плановых технических работ)."),
    ("NF-03", "Безопасность", "Доступ к системе и управлению путями должен осуществляться строго через авторизацию (по ролям: диспетчер, инженер)."),
    ("NF-04", "Масштабируемость", "Система должна поддерживать подключение новых датчиков (например, добавление носимых устройств на новых животных или установка новых сканеров) без потери производительности."),
    ("NF-05", "Отказоустойчивость", "При выходе из строя одного из датчиков система должна сохранять работоспособность за счет дублирования данных с соседних узлов."),
]


# CSS — ТЕМНЫЙ ИНТЕРФЕЙС, НЕОНОВЫЕ РАМКИ И СВЕТЛЫЕ КАРТОЧКИ

CUSTOM_CSS = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Montserrat:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #03050A;
        --panel: #0A0F1D;
        --panel-alt: #111827;
        --indigo: #4F46E5;
        --orange: #FF8C00;
        --cyan: #00F0FF;
        --text: #E5E7EB;
        --muted: #94A3B8;
        --primary-color: #FF8C00;
    }
    html { accent-color: #FF8C00; }

    /* Единая типографика окон и универсальная неоновая прокрутка. */
    * {
        scrollbar-width: thin;
        scrollbar-color: #7667F4 #121936;
    }
    *::-webkit-scrollbar { width: 13px; height: 13px; }
    *::-webkit-scrollbar-track {
        background: linear-gradient(180deg, #111532 0%, #172448 52%, #10172E 100%);
        border: 1px solid rgba(0, 240, 255, 0.22);
        border-radius: 999px;
    }
    *::-webkit-scrollbar-thumb {
        min-height: 34px;
        border: 2px solid #11172D;
        border-radius: 999px;
        background-color: #4F46E5;
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='20' viewBox='0 0 12 20'%3E%3Cpath d='M7.2 0.8L1.4 10.8h3.8l-0.9 8.4 7-11.5H7.2z' fill='%23FFC266' stroke='%23FF8C00' stroke-width='0.8' stroke-linejoin='round'/%3E%3C/svg%3E"),
            linear-gradient(180deg, #4F46E5 0%, #8B5CF6 44%, #00CFEF 100%);
        background-repeat: no-repeat, no-repeat;
        background-position: center, center;
        background-size: 11px 19px, 100% 100%;
        box-shadow: 0 0 8px rgba(0, 240, 255, 0.42), 0 0 12px rgba(139, 92, 246, 0.30);
    }
    *::-webkit-scrollbar-thumb:hover {
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='20' viewBox='0 0 12 20'%3E%3Cpath d='M7.2 0.8L1.4 10.8h3.8l-0.9 8.4 7-11.5H7.2z' fill='%23FFE08A' stroke='%23FF8C00' stroke-width='0.8' stroke-linejoin='round'/%3E%3C/svg%3E"),
            linear-gradient(180deg, #6257F4 0%, #A46AF7 44%, #00F0FF 100%);
        box-shadow: 0 0 11px rgba(0, 240, 255, 0.70), 0 0 14px rgba(255, 140, 0, 0.25);
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: radial-gradient(circle at center, #0A0F1D 0%, #03050A 68%, #000000 100%) !important;
        color: var(--text) !important;
        font-family: 'Montserrat', sans-serif !important;
    }

    .stApp {
        box-shadow: inset 0 0 190px 42px rgba(0, 0, 0, 0.82);
    }

    [data-testid="stHeader"], #MainMenu, header, footer {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        max-width: 1720px;
        padding-top: 1.0rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label, span, div {
        font-family: 'Montserrat', sans-serif;
    }

    .hero-title {
        color: #F1F5F9;
        text-align: center;
        font-weight: 800;
        letter-spacing: 1.15px;
        font-size: clamp(1.45rem, 2.7vw, 2.55rem);
        line-height: 1.2;
        text-shadow: 0 0 10px rgba(79, 70, 229, 0.85),
                     0 0 27px rgba(79, 70, 229, 0.34);
        margin: 0.1rem 0 0.25rem;
    }

    .hero-subtitle {
        color: #94A3B8;
        text-align: center;
        text-transform: uppercase;
        letter-spacing: 0.17em;
        font-size: 0.69rem;
        margin: 0 0 1.1rem;
    }

    .section-heading {
        color: #C7D2FE;
        font-size: 1.04rem;
        font-weight: 800;
        letter-spacing: 0.055em;
        text-transform: uppercase;
        border-left: 3px solid var(--orange);
        padding-left: 0.75rem;
        margin: 0.55rem 0 0.95rem;
    }

    .small-muted {
        color: #94A3B8;
        font-size: 0.78rem;
        line-height: 1.55;
    }

    .glass-card {
        background: linear-gradient(145deg, rgba(16, 26, 44, 0.96), rgba(7, 12, 23, 0.98));
        border: 1px solid rgba(79, 70, 229, 0.62);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin: 0.35rem 0 0.75rem;
        color: #E5E7EB;
        box-shadow: 0 0 15px rgba(79, 70, 229, 0.10);
    }

    .glass-card h4 {
        color: #A5B4FC;
        margin: 0 0 0.55rem;
        font-size: 0.94rem;
        font-weight: 800;
    }

    .glass-card p, .glass-card li {
        color: #CBD5E1;
        font-size: 0.81rem;
        line-height: 1.6;
        margin-bottom: 0.45rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        border: 1px solid rgba(0, 240, 255, 0.35);
        border-radius: 999px;
        padding: 0.32rem 0.7rem;
        color: #DFFBFF;
        background: rgba(0, 240, 255, 0.06);
        font-size: 0.73rem;
        font-weight: 700;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        display: inline-block;
        border-radius: 50%;
        background: #22C55E;
        box-shadow: 0 0 9px currentColor;
    }

    .metric-label {
        color: #94A3B8;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
    }

    .neon-number {
        color: #00F0FF;
        font-weight: 800;
        text-shadow: 0 0 8px rgba(0, 240, 255, 0.35);
    }

    [data-testid="stMetric"] {
        background: rgba(10, 15, 29, 0.78);
        border: 1px solid rgba(79, 70, 229, 0.48);
        border-radius: 12px;
        padding: 0.65rem 0.85rem;
        box-shadow: 0 0 12px rgba(79, 70, 229, 0.08);
        min-height: 94px;
    }

    [data-testid="stMetricLabel"] { color: #A5B4FC !important; }
    [data-testid="stMetricValue"] { color: #F8FAFC !important; }

    /* Навигация: активный раздел подсвечивается фирменным оранжевым. */
    [data-testid="stRadio"] [role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    [data-testid="stRadio"] [role="radio"] {
        border: 1px solid rgba(79, 70, 229, 0.58) !important;
        border-radius: 10px !important;
        padding: 0.52rem 0.90rem !important;
        background: rgba(10, 15, 29, 0.90) !important;
        color: #C7D2FE !important;
        transition: all 0.18s ease;
    }
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] {
        border-color: #FF8C00 !important;
        background: rgba(255, 140, 0, 0.13) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 11px rgba(255, 140, 0, 0.40), inset 0 0 9px rgba(255, 140, 0, 0.08);
    }
    [data-testid="stRadio"] [role="radio"]:hover {
        border-color: #FF8C00 !important;
        box-shadow: 0 0 10px rgba(255, 140, 0, 0.25);
    }
    [data-baseweb="menu"] [role="option"][aria-selected="true"],
    [data-baseweb="menu"] [role="option"]:hover {
        background: rgba(255, 140, 0, 0.16) !important;
        color: #FFFFFF !important;
    }
    [data-baseweb="input"]:focus-within,
    [data-baseweb="select"]:focus-within,
    [data-testid="stDateInput"]:focus-within {
        border-color: #FF8C00 !important;
        box-shadow: 0 0 0 1px rgba(255,140,0,0.30), 0 0 10px rgba(255,140,0,0.18) !important;
    }
    [data-baseweb="tab-highlight"] { background-color: #FF8C00 !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { border-bottom-color: rgba(255,140,0,0.45); }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        background: rgba(255, 140, 0, 0.11) !important;
        border-bottom: 2px solid #FF8C00 !important;
        box-shadow: 0 0 10px rgba(255, 140, 0, 0.16);
    }

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button,
    [data-testid="stFormSubmitButton"] button {
        border: 1px solid rgba(0, 240, 255, 0.52);
        border-radius: 9px;
        background: linear-gradient(120deg, rgba(79, 70, 229, 0.24), rgba(255, 140, 0, 0.10));
        color: #F8FAFC;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
        min-height: 2.55rem;
        transition: all 0.18s ease;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        border-color: #FF8C00 !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 13px rgba(255, 140, 0, 0.34);
        transform: translateY(-1px);
    }
    [data-testid="stButton"] button:focus,
    [data-testid="stButton"] button:active,
    [data-testid="stDownloadButton"] button:focus,
    [data-testid="stFormSubmitButton"] button:focus {
        border-color: #FF8C00 !important;
        box-shadow: 0 0 0 1px rgba(255,140,0,0.35), 0 0 13px rgba(255,140,0,0.30) !important;
        outline: none !important;
    }

    [data-testid="stSelectbox"] label,
    [data-testid="stSlider"] label,
    [data-testid="stDateInput"] label,
    [data-testid="stTextInput"] label,
    [data-testid="stTextArea"] label,
    [data-testid="stNumberInput"] label {
        color: #C7D2FE !important;
        font-weight: 600;
        font-size: 0.82rem;
    }

    [data-baseweb="select"] > div,
    [data-testid="stDateInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {
        background: #101A2C !important;
        color: #F8FAFC !important;
        border-color: #4F46E5 !important;
        border-radius: 8px !important;
    }

    /* Ползунки параметров: индиго → фиолетовый → неоново-голубой. */
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background: linear-gradient(90deg, #4F46E5 0%, #8B5CF6 48%, #00F0FF 100%) !important;
    }
    [data-testid="stSlider"] [role="slider"] {
        background: linear-gradient(145deg, #FFC266, #FF8C00) !important;
        border: 2px solid #FFD28A !important;
        box-shadow: 0 0 8px rgba(255, 140, 0, 0.80), 0 0 14px rgba(255, 194, 102, 0.38) !important;
    }
    [data-testid="stSlider"] [role="slider"]::after {
        content: 'ϟ';
        color: #4B2B08;
        font-size: 15px;
        font-weight: 900;
        line-height: 1;
        position: absolute;
        inset: 0;
        display: grid;
        place-items: center;
        text-shadow: 0 0 3px rgba(255,245,210,0.8);
        pointer-events: none;
    }

    /* Модальные окна: компактные, центральные, с затемнением фона. */
    [data-testid="stDialog"] {
        background: rgba(0, 2, 10, 0.82) !important;
        backdrop-filter: blur(5px);
    }
    [data-testid="stDialog"] > div > div,
    [data-testid="stDialog"] [role="dialog"] {
        background: linear-gradient(145deg, #0D1530, #090E1D) !important;
        border: 1.5px solid transparent !important;
        border-radius: 17px !important;
        background-image: linear-gradient(145deg, #0D1530, #090E1D),
                          linear-gradient(135deg, #00F0FF 0%, #6657F5 48%, #A855F7 100%) !important;
        background-origin: border-box !important;
        background-clip: padding-box, border-box !important;
        box-shadow: 0 0 22px rgba(0, 240, 255, 0.20),
                    0 0 30px rgba(124, 58, 237, 0.24) !important;
        max-height: 82vh !important;
        overflow-y: auto !important;
    }
    [data-testid="stDialog"] h1,
    [data-testid="stDialog"] h2,
    [data-testid="stDialog"] h3,
    [data-testid="stDialog"] h4 { color: #DCE6FF !important; }
    [data-testid="stDialog"] p,
    [data-testid="stDialog"] label { color: #D4DDF0 !important; }
    [data-testid="stDialog"] [data-testid="stButton"] button {
        color: #F8FAFC !important;
        border-color: #7166E8 !important;
        background: #121A36 !important;
    }
    [data-testid="stDialog"]:has(.author-dialog-panel) [role="dialog"] {
        width: min(700px, 92vw) !important;
        max-width: 700px !important;
    }
    [data-testid="stDialog"]:has(.author-dialog-panel) h1,
    [data-testid="stDialog"]:has(.author-dialog-panel) h2 {
        color: #172554 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }

    /* Компактные справочные секции. */
    .reference-section {
        background: linear-gradient(145deg, rgba(35, 30, 91, 0.96), rgba(10, 15, 29, 0.98));
        border: 1px solid rgba(0, 240, 255, 0.30);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin: 0.35rem 0 0.7rem;
        box-shadow: 0 0 12px rgba(79, 70, 229, 0.14);
    }
    .reference-section h4 { color: #C8C1FF !important; margin: 0 0 0.45rem; font-weight: 800; }
    .reference-section p, .reference-section li { color: #E2E8F0 !important; font-size: 0.80rem; line-height: 1.55; margin-bottom: 0.35rem; }

    /* Таблицы требований. */
    .docs-table-wrap {
        width: 100%;
        max-height: 64vh;
        overflow: auto;
        border: 1.5px solid transparent;
        border-radius: 12px;
        background: linear-gradient(#17143B, #17143B) padding-box,
                    linear-gradient(135deg, #00F0FF, #5B4BFF, #A855F7, #00F0FF) border-box;
        box-shadow: 0 0 12px rgba(0, 240, 255, 0.24), 0 0 18px rgba(124, 58, 237, 0.22);
        padding: 0.30rem;
    }
    table.requirements-table {
        border-collapse: separate;
        border-spacing: 0;
        width: 100%;
        min-width: 680px;
        background: #17143B;
        color: #F8FAFC;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.79rem;
    }
    table.requirements-table th {
        position: sticky;
        top: 0;
        z-index: 1;
        background: linear-gradient(110deg, #35217F, #4F46E5 60%, #5737A9);
        color: #FFFFFF;
        padding: 0.82rem 0.72rem;
        text-align: left;
        border: 1px solid rgba(174, 160, 255, 0.48);
        text-shadow: 0 0 7px rgba(0, 240, 255, 0.18);
    }
    table.requirements-table td {
        border: 1px solid rgba(112, 104, 235, 0.52);
        color: #F1F5F9;
        background: #17143B;
        padding: 0.76rem 0.70rem;
        vertical-align: top;
        line-height: 1.55;
    }
    table.requirements-table tr:nth-child(even) td { background: #211B55; }
    table.requirements-table td:first-child {
        color: #D9B8FF;
        background: rgba(102, 67, 190, 0.35) !important;
        font-weight: 800;
        text-shadow: 0 0 8px rgba(168, 85, 247, 0.68);
        border-right-color: #A855F7;
        white-space: nowrap;
    }
    table.requirements-table td strong { color: #FFC266; }
    table.requirements-table td:first-child strong {
        color: #D9B8FF !important;
        text-shadow: 0 0 8px rgba(168, 85, 247, 0.78);
    }

    .role-restrictions { list-style: none; padding-left: 0.2rem; color: #E2E8F0; }
    .role-restrictions li {
        position: relative;
        padding-left: 1.45rem;
        margin: 0.55rem 0;
        color: #E2E8F0;
        font-size: 0.82rem;
        line-height: 1.5;
    }
    .role-restrictions li::before {
        content: '✕'; color: #FFC266; font-weight: 800; position: absolute; left: 0;
    }

    /* Три светлые карточки в документации. */
    .st-key-docs-requirements-card,
    .st-key-docs-roles-card,
    .st-key-docs-glossary-card {
        background: #F8FAFC;
        border: 1.5px solid #4F46E5;
        border-radius: 16px;
        padding: 1rem 1rem 0.75rem;
        min-height: 290px;
        box-shadow: 0 0 13px rgba(79, 70, 229, 0.14);
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .st-key-docs-requirements-card:hover,
    .st-key-docs-roles-card:hover,
    .st-key-docs-glossary-card:hover {
        border-color: #00F0FF;
        box-shadow: 0 0 17px rgba(0, 240, 255, 0.28);
    }
    .doc-card-title {
        color: #1E293B;
        font-size: 1rem;
        font-weight: 800;
        line-height: 1.35;
        margin: 0.35rem 0 0.45rem;
    }
    .doc-card-desc {
        color: #64748B;
        font-size: 0.76rem;
        line-height: 1.5;
        min-height: 48px;
        margin-bottom: 0.8rem;
    }
    .doc-card-symbol {
        color: #4F46E5;
        font-size: 1.6rem;
        font-weight: 700;
        line-height: 1;
    }
    .st-key-docs-requirements-card [data-testid="stButton"] button,
    .st-key-docs-roles-card [data-testid="stButton"] button,
    .st-key-docs-glossary-card [data-testid="stButton"] button {
        background: #FFFFFF !important;
        color: #1E293B !important;
        border: 1.5px solid #4F46E5 !important;
        border-radius: 10px !important;
        min-height: 56px !important;
        white-space: normal !important;
        box-shadow: 0 3px 10px rgba(79, 70, 229, 0.08);
        font-size: 0.78rem !important;
    }
    .st-key-docs-requirements-card [data-testid="stButton"] button:hover,
    .st-key-docs-roles-card [data-testid="stButton"] button:hover,
    .st-key-docs-glossary-card [data-testid="stButton"] button:hover {
        background: #EEF2FF !important;
        border-color: #00F0FF !important;
        box-shadow: 0 0 14px rgba(79, 70, 229, 0.32) !important;
    }

    .parameter-chip {
        display: inline-flex;
        width: 2.25rem;
        height: 2.25rem;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        border: 1.5px solid #00F0FF;
        color: #DFFBFF;
        background: rgba(0, 240, 255, 0.07);
        box-shadow: 0 0 10px rgba(0, 240, 255, 0.25);
        font-weight: 800;
        margin-right: 0.6rem;
    }

    .author-dialog-panel {
        font-family: 'DM Sans', sans-serif !important;
        color: #172554;
        background: linear-gradient(145deg, #FBFDFF, #EEF4FF);
        border: 2px solid transparent;
        border-radius: 15px;
        background-image: linear-gradient(145deg, #FBFDFF, #EEF4FF),
                          linear-gradient(125deg, #00F0FF 0%, #4F46E5 48%, #A855F7 100%);
        background-origin: border-box;
        background-clip: padding-box, border-box;
        padding: 1.15rem 1.25rem;
        margin: 0.1rem auto 0.45rem;
        max-width: 650px;
        box-shadow: 0 0 18px rgba(0, 240, 255, 0.23), 0 0 24px rgba(124, 58, 237, 0.18);
    }
    .author-dialog-panel .author-kicker {
        color: #4F46E5;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.66rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .author-dialog-panel h2 {
        color: #172554 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.25rem;
        line-height: 1.25;
        margin: 0 0 0.55rem;
    }
    .author-dialog-panel h3 {
        color: #243B75 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.91rem;
        margin: 0.8rem 0 0.25rem;
    }
    .author-dialog-panel p {
        color: #24324F !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.79rem;
        line-height: 1.53;
        margin: 0.25rem 0 0.48rem;
    }
    .author-dialog-panel .author-techline {
        color: #334155;
        font-size: 0.75rem;
        line-height: 1.55;
        background: rgba(79, 70, 229, 0.055);
        border: 1px solid rgba(79, 70, 229, 0.14);
        border-radius: 9px;
        padding: 0.55rem 0.7rem;
        margin-top: 0.4rem;
    }
    .author-dialog-panel .author-footer {
        border-top: 1px solid rgba(79, 70, 229, 0.24);
        margin-top: 0.8rem;
        padding-top: 0.7rem;
        color: #172554;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.79rem;
    }
    .author-dialog-panel .author-footer strong {
        color: #172554;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.98rem;
    }
    .author-dialog-panel .author-footer small { color: #64748B; }

    .emergency-alert {
        border: 1px solid rgba(255, 65, 95, 0.96);
        border-radius: 13px;
        padding: 0.9rem 1.05rem;
        color: #FFE8ED;
        background: linear-gradient(120deg, rgba(76, 10, 27, 0.92), rgba(25, 9, 23, 0.96));
        box-shadow: 0 0 12px rgba(239, 68, 68, 0.42), inset 0 0 16px rgba(239, 68, 68, 0.09);
        animation: emergencyPulse 2.1s ease-in-out infinite;
        transform-origin: center;
    }
    .emergency-alert strong { color: #FFFFFF; letter-spacing: 0.035em; }
    .emergency-alert p { color: #FFD8E0; margin: 0.35rem 0 0; font-size: 0.82rem; line-height: 1.5; }
    @keyframes emergencyPulse {
        0%, 100% { transform: scale(1); box-shadow: 0 0 10px rgba(239, 68, 68, 0.40), inset 0 0 12px rgba(239, 68, 68, 0.08); }
        50% { transform: scale(1.012); box-shadow: 0 0 20px rgba(239, 68, 68, 0.72), 0 0 30px rgba(239, 68, 68, 0.24), inset 0 0 17px rgba(239, 68, 68, 0.13); }
    }
    .st-key-archive-jump [data-testid="stButton"] button {
        border: 1.5px solid #00F0FF !important;
        background: linear-gradient(110deg, rgba(79,70,229,0.24), rgba(0,240,255,0.11)) !important;
        box-shadow: 0 0 12px rgba(0,240,255,0.28);
    }
    .st-key-archive-jump [data-testid="stButton"] button:hover {
        transform: scale(1.025);
        box-shadow: 0 0 18px rgba(0,240,255,0.65) !important;
    }

    [data-testid="stAlert"] { border-radius: 10px; }
    [data-testid="stDataFrame"] { border: 1px solid rgba(79, 70, 229, 0.38); border-radius: 10px; overflow: hidden; }
    hr { border-color: rgba(79, 70, 229, 0.34); }

    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .st-key-docs-requirements-card,
        .st-key-docs-roles-card,
        .st-key-docs-glossary-card { min-height: auto; }
    }

    /* ================================================================
       ЕДИНАЯ ФИНАЛЬНАЯ ТЕМА
       ================================================================ */
    :root, html, body {
        accent-color: #FF8C00 !important;
        --primary-color: #FF8C00 !important;
        --st-primary-color: #FF8C00 !important;
    }
    input[type="radio"], input[type="checkbox"] {
        accent-color: #FF8C00 !important;
    }

    * {
        scrollbar-width: thin !important;
        scrollbar-color: #8271F5 #11172D !important;
    }
    *::-webkit-scrollbar,
    [data-testid="stDialog"]::-webkit-scrollbar,
    [data-testid="stDialog"] *::-webkit-scrollbar,
    .docs-table-wrap::-webkit-scrollbar,
    .reference-section::-webkit-scrollbar {
        width: 14px !important;
        height: 14px !important;
    }
    *::-webkit-scrollbar-track,
    [data-testid="stDialog"] *::-webkit-scrollbar-track,
    .docs-table-wrap::-webkit-scrollbar-track,
    .reference-section::-webkit-scrollbar-track {
        background: linear-gradient(180deg, #111532 0%, #22205A 48%, #101A36 100%) !important;
        border: 1px solid rgba(0, 240, 255, 0.42) !important;
        border-radius: 999px !important;
    }
    *::-webkit-scrollbar-thumb,
    [data-testid="stDialog"] *::-webkit-scrollbar-thumb,
    .docs-table-wrap::-webkit-scrollbar-thumb,
    .reference-section::-webkit-scrollbar-thumb {
        min-height: 36px !important;
        border: 2px solid #11172D !important;
        border-radius: 999px !important;
        background-color: #4F46E5 !important;
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='22' viewBox='0 0 14 22'%3E%3Cpath d='M8.4 0.8L1.5 12h4.7l-1 9.1 7.3-12H7.8z' fill='%23FFD166' stroke='%23FF8C00' stroke-width='1.1' stroke-linejoin='round'/%3E%3C/svg%3E"),
            linear-gradient(180deg, #4F46E5 0%, #8B5CF6 48%, #00E5FF 100%) !important;
        background-repeat: no-repeat, no-repeat !important;
        background-position: center center, center center !important;
        background-size: 12px 20px, 100% 100% !important;
        box-shadow: 0 0 9px rgba(0,240,255,.52), 0 0 15px rgba(139,92,246,.46) !important;
    }
    *::-webkit-scrollbar-thumb:hover,
    [data-testid="stDialog"] *::-webkit-scrollbar-thumb:hover,
    .docs-table-wrap::-webkit-scrollbar-thumb:hover,
    .reference-section::-webkit-scrollbar-thumb:hover {
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='22' viewBox='0 0 14 22'%3E%3Cpath d='M8.4 0.8L1.5 12h4.7l-1 9.1 7.3-12H7.8z' fill='%23FFE29A' stroke='%23FF9A1F' stroke-width='1.2' stroke-linejoin='round'/%3E%3C/svg%3E"),
            linear-gradient(180deg, #665CF7 0%, #A56BFA 48%, #00F0FF 100%) !important;
        box-shadow: 0 0 12px rgba(0,240,255,.78), 0 0 18px rgba(139,92,246,.62) !important;
    }

    [data-testid="stRadio"] [role="radio"],
    [data-testid="stCheckbox"] label,
    [data-testid="stTabs"] button[role="tab"],
    [data-baseweb="tab"] {
        --primary-color: #FF8C00 !important;
        --st-primary-color: #FF8C00 !important;
    }
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] {
        border: 1.5px solid #FF8C00 !important;
        background: linear-gradient(110deg, rgba(255,140,0,.17), rgba(255,194,102,.07)) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 9px rgba(255,140,0,.42), 0 0 18px rgba(255,140,0,.22) !important;
    }
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] > div:first-child,
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] svg,
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] input {
        border-color: #FF8C00 !important;
        color: #FF8C00 !important;
        accent-color: #FF8C00 !important;
        fill: #FF8C00 !important;
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"],
    [data-baseweb="tab-highlight"] {
        background: #FF8C00 !important;
        box-shadow: 0 0 10px rgba(255,140,0,.65) !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        border-bottom: 2px solid #FF8C00 !important;
        box-shadow: 0 0 12px rgba(255,140,0,.24) !important;
    }
    [data-baseweb="menu"] [role="option"][aria-selected="true"],
    [data-baseweb="menu"] [role="option"]:hover {
        background: rgba(255,140,0,.20) !important;
        color: #FFFFFF !important;
    }
    [data-testid="stButton"] button:focus-visible,
    [data-testid="stDownloadButton"] button:focus-visible,
    [data-testid="stFormSubmitButton"] button:focus-visible,
    [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
    [data-testid="stDateInput"]:focus-within,
    [data-testid="stTextInput"]:focus-within,
    [data-testid="stNumberInput"]:focus-within {
        outline: 1px solid #FF8C00 !important;
        border-color: #FF8C00 !important;
        box-shadow: 0 0 0 1px rgba(255,140,0,.32), 0 0 13px rgba(255,140,0,.26) !important;
    }

    div[data-testid="stDialog"] {
        position: fixed !important;
        inset: 0 !important;
        z-index: 99999 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100vw !important;
        height: 100vh !important;
        max-width: 100vw !important;
        max-height: 100vh !important;
        padding: 18px !important;
        background: rgba(0, 2, 12, 0.86) !important;
        backdrop-filter: blur(7px) brightness(.48) saturate(.72) !important;
        -webkit-backdrop-filter: blur(7px) brightness(.48) saturate(.72) !important;
    }
    div[data-testid="stDialog"] [role="dialog"] {
        box-sizing: border-box !important;
        margin: auto !important;
        max-height: 84vh !important;
        overflow-y: auto !important;
        border: 2px solid transparent !important;
        border-radius: 18px !important;
        background:
            linear-gradient(145deg, #0B1230, #080D1D) padding-box,
            linear-gradient(125deg, #00F0FF 0%, #4F46E5 42%, #A855F7 72%, #00F0FF 100%) border-box !important;
        box-shadow: 0 0 18px rgba(0,240,255,.32), 0 0 34px rgba(124,58,237,.25), 0 22px 70px rgba(0,0,0,.58) !important;
    }
    div[data-testid="stDialog"] [role="dialog"] h1,
    div[data-testid="stDialog"] [role="dialog"] h2,
    div[data-testid="stDialog"] [role="dialog"] h3,
    div[data-testid="stDialog"] [role="dialog"] h4 {
        font-family: 'Space Grotesk', sans-serif !important;
    }

    div[data-testid="stDialog"]:has(.author-dialog-panel) [role="dialog"] {
        width: min(540px, calc(100vw - 36px)) !important;
        max-width: 540px !important;
        max-height: 82vh !important;
        padding: 1.25rem 1.35rem !important;
        background:
            linear-gradient(145deg, #FBFDFF 0%, #EEF4FF 100%) padding-box,
            linear-gradient(125deg, #00F0FF 0%, #4F46E5 44%, #A855F7 76%, #00F0FF 100%) border-box !important;
        box-shadow: 0 0 18px rgba(0,240,255,.42), 0 0 30px rgba(124,58,237,.32), 0 22px 70px rgba(0,0,0,.62) !important;
    }
    div[data-testid="stDialog"]:has(.author-dialog-panel) [role="dialog"] h1,
    div[data-testid="stDialog"]:has(.author-dialog-panel) [role="dialog"] h2,
    div[data-testid="stDialog"]:has(.author-dialog-panel) [role="dialog"] h3 {
        color: #14285B !important;
    }
    .author-dialog-panel {
        width: 100% !important;
        max-width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        border-radius: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
        color: #172B5B !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    .author-dialog-panel .author-kicker {
        color: #6554C8 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: .66rem !important;
        font-weight: 800 !important;
        letter-spacing: .15em !important;
        margin: 0 0 .42rem !important;
    }
    .author-dialog-panel h2 {
        color: #14285B !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.28rem !important;
        line-height: 1.22 !important;
        margin: 0 0 .55rem !important;
    }
    .author-dialog-panel h3 {
        color: #243B75 !important;
        font-size: .91rem !important;
        margin: .72rem 0 .18rem !important;
    }
    .author-dialog-panel p {
        color: #24324F !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: .79rem !important;
        line-height: 1.48 !important;
        margin: .20rem 0 .42rem !important;
    }
    .author-dialog-panel .author-intro {
        color: #172B5B !important;
        font-weight: 600 !important;
    }
    .author-dialog-panel .author-techline {
        color: #24324F !important;
        font-size: .75rem !important;
        line-height: 1.5 !important;
        background: rgba(79,70,229,.055) !important;
        border: 1px solid rgba(79,70,229,.20) !important;
        border-radius: 9px !important;
        padding: .56rem .68rem !important;
        margin-top: .38rem !important;
    }
    .author-dialog-panel .author-note {
        font-size: .73rem !important;
        color: #4B5875 !important;
    }
    .author-dialog-panel .author-footer {
        display: flex !important;
        flex-direction: column !important;
        gap: .15rem !important;
        border-top: 1px solid rgba(79,70,229,.25) !important;
        margin-top: .72rem !important;
        padding-top: .62rem !important;
        color: #172B5B !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: .68rem !important;
        letter-spacing: .08em !important;
    }
    .author-dialog-panel .author-footer .team-member {
        display: block !important;
        color: #14285B !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: .90rem !important;
        font-weight: 600 !important;
        line-height: 1.45 !important;
        letter-spacing: 0 !important;
        margin: 0 !important;
    }
    .author-dialog-panel .author-footer small {
        color: #64748B !important;
        font-size: .70rem !important;
        letter-spacing: 0 !important;
    }
    .author-dialog-panel .author-footer a {
        color: #4F46E5 !important;
        text-decoration: none !important;
        font-weight: 700 !important;
    }
    .author-dialog-panel .author-footer a:hover {
        color: #0891B2 !important;
        text-decoration: underline !important;
    }

    .reference-section {
        background: linear-gradient(145deg, rgba(32,25,91,.98), rgba(10,15,35,.99)) !important;
        border: 1.5px solid transparent !important;
        background-image:
            linear-gradient(145deg, rgba(32,25,91,.98), rgba(10,15,35,.99)),
            linear-gradient(125deg, rgba(0,240,255,.78), rgba(79,70,229,.90), rgba(168,85,247,.90)) !important;
        background-origin: border-box !important;
        background-clip: padding-box, border-box !important;
        border-radius: 12px !important;
        box-shadow: 0 0 12px rgba(0,240,255,.16), 0 0 18px rgba(124,58,237,.18) !important;
    }
    .reference-section h4 { color: #D8D2FF !important; }
    .reference-section p, .reference-section li { color: #F1F5FF !important; }

    .docs-table-wrap {
        max-height: 64vh !important;
        overflow: auto !important;
        border: 2px solid transparent !important;
        border-radius: 13px !important;
        background: linear-gradient(#17143B,#17143B) padding-box,
                    linear-gradient(135deg,#00F0FF 0%,#5750F5 38%,#A855F7 72%,#00F0FF 100%) border-box !important;
        box-shadow: 0 0 15px rgba(0,240,255,.32), 0 0 24px rgba(124,58,237,.27) !important;
        padding: .28rem !important;
    }
    table.requirements-table {
        background: #17143B !important;
        color: #FFFFFF !important;
        border-collapse: separate !important;
        border-spacing: 0 !important;
        width: 100% !important;
    }
    table.requirements-table th {
        background: linear-gradient(110deg,#38207E 0%,#4F46E5 55%,#673AB7 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(0,240,255,.52) !important;
        text-shadow: 0 0 8px rgba(0,240,255,.34) !important;
    }
    table.requirements-table td {
        color: #F8FAFC !important;
        background: #17143B !important;
        border: 1px solid rgba(105,92,235,.68) !important;
    }
    table.requirements-table tr:nth-child(even) td {
        background: #211B55 !important;
    }
    table.requirements-table td:first-child {
        color: #FFFFFF !important;
        background: linear-gradient(135deg,#5722A6,#7535C8) !important;
        border-right: 1px solid #C084FC !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 800 !important;
        text-shadow: 0 0 7px rgba(216,180,254,.84), 0 0 13px rgba(168,85,247,.78) !important;
        box-shadow: inset 0 0 12px rgba(192,132,252,.20) !important;
        white-space: nowrap !important;
    }
    table.requirements-table td strong { color: #FFFFFF !important; }

    .emergency-alert {
        border: 1.5px solid #FF3B5C !important;
        box-shadow: 0 0 13px rgba(255,35,75,.58),
                    0 0 26px rgba(255,35,75,.30),
                    inset 0 0 17px rgba(255,35,75,.12) !important;
        animation: emergencyPulse 1.9s ease-in-out infinite !important;
    }
    @keyframes emergencyPulse {
        0%,100% { transform: scale(1); box-shadow: 0 0 11px rgba(255,35,75,.46), inset 0 0 12px rgba(255,35,75,.10); }
        50% { transform: scale(1.014); box-shadow: 0 0 20px rgba(255,35,75,.82), 0 0 34px rgba(255,35,75,.38), inset 0 0 18px rgba(255,35,75,.16); }
    }

    .st-key-archive-jump [data-testid="stButton"] button {
        background: linear-gradient(110deg,rgba(36,31,100,.98),rgba(20,32,74,.98)) !important;
        border: 1.5px solid #00F0FF !important;
        color: #E9FBFF !important;
        box-shadow: 0 0 12px rgba(0,240,255,.42), 0 0 20px rgba(79,70,229,.25) !important;
    }
    .st-key-archive-jump [data-testid="stButton"] button:hover {
        transform: scale(1.035) !important;
        box-shadow: 0 0 17px rgba(0,240,255,.78), 0 0 26px rgba(79,70,229,.42) !important;
    }

    /* Графики остаются статичными по размеру: без оранжевой рамки и свечения. */
    [data-testid="stPlotlyChart"],
    [data-testid="stPlotlyChart"]:hover,
    [data-testid="stPlotlyChart"]:focus,
    [data-testid="stPlotlyChart"]:focus-within {
        border: none !important;
        outline: none !important;
        background: transparent !important;
        box-shadow: none !important;
        transform: none !important;
        filter: none !important;
        transition: none !important;
        cursor: default !important;
    }
    [data-testid="stPlotlyChart"] .js-plotly-plot {
        border: none !important;
        outline: none !important;
        box-shadow: none !important;
    }
    </style>
"""