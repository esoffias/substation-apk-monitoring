
from pathlib import Path
import base64
import json

import streamlit as st
import streamlit.components.v1 as components


def render_panorama_page(facility: str):

    # ==========================================
    # 1. ЗАГОЛОВОК
    # ==========================================

    st.markdown(
        '<div class="section-heading">'
        '3D-ОСМОТР ПОДСТАНЦИИ'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"**Контролируемый объект:** {facility}"
    )

    st.caption(
        "Интерактивная панорама с информационными "
        "точками оборудования."
    )

    # ==========================================
    # 2. ЗАГРУЗКА ИЗОБРАЖЕНИЯ
    # ==========================================

    project_dir = Path(__file__).resolve().parent
    image_path = project_dir / "pano1.jpg"

    if not image_path.is_file():
        st.error(
            "Не найден файл pano1.jpg. "
            "Поместите изображение в корневую папку "
            "проекта рядом с app.py."
        )
        return

    try:
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(
                image_file.read()
            ).decode("utf-8")

    except OSError as error:
        st.error(f"Ошибка загрузки изображения: {error}")
        return

    image_uri = "data:image/jpeg;base64," + image_data
    panorama_data = json.dumps(image_uri)

    # ==========================================
    # 3. ИНФОРМАЦИЯ ОБ ОБОРУДОВАНИИ
    # ==========================================

    hotspots = [
        {
            "pitch": -5,
            "yaw": 35,
            "type": "info",
            "text": (
                "<b>СИЛОВОЙ ТРАНСФОРМАТОР</b><br><br>"
                "Назначение: преобразование напряжения.<br>"
                "Состояние: исправен.<br>"
                "Температура: 65 °C.<br>"
                "Нагрузка: 72%.<br>"
                "Напряжение: 10 кВ."
            )
        },
        {
            "pitch": 0,
            "yaw": -45,
            "type": "info",
            "text": (
                "<b>ВЫКЛЮЧАТЕЛЬ</b><br><br>"
                "Назначение: коммутация электрической цепи.<br>"
                "Состояние: включен.<br>"
                "Тип оборудования: высоковольтный.<br>"
                "Техническое состояние: норма."
            )
        },
        {
            "pitch": 10,
            "yaw": 120,
            "type": "info",
            "text": (
                "<b>РАСПРЕДЕЛИТЕЛЬНОЕ УСТРОЙСТВО</b><br><br>"
                "Назначение: распределение электроэнергии.<br>"
                "Состояние: исправно.<br>"
                "Контроль: визуальный осмотр.<br>"
                "Замечания: отсутствуют."
            )
        }
    ]

    hotspots_data = json.dumps(
        hotspots,
        ensure_ascii=False
    )

    # ==========================================
    # 4. HTML И ИНТЕРАКТИВНАЯ ПАНОРАМА
    # ==========================================

    html_code = f"""
    <!DOCTYPE html>
    <html lang="ru">

    <head>
        <meta charset="UTF-8">

        <meta name="viewport"
              content="width=device-width, initial-scale=1.0">

        <link
            rel="stylesheet"
            href="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.css"
        >

        <script
            src="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.js">
        </script>

        <style>

            * {{
                box-sizing: border-box;
            }}

            html, body {{
                margin: 0;
                padding: 0;
                background: #03050a;
                font-family: Arial, sans-serif;
                overflow: hidden;
            }}

            #panorama {{
                width: 100%;
                height: 600px;
                border-radius: 12px;
                overflow: hidden;
                border: 1px solid #00eaff;
                box-shadow:
                    0 0 15px rgba(0, 234, 255, 0.18);
            }}

            .pnlm-hotspot-base {{
                background: #00eaff !important;
                border: 2px solid white !important;
                border-radius: 50% !important;
                width: 20px !important;
                height: 20px !important;
                box-shadow:
                    0 0 10px #00eaff,
                    0 0 20px #00eaff !important;
                cursor: pointer !important;
            }}

            .pnlm-hotspot-base:hover {{
                transform: scale(1.3);
            }}

            .pnlm-tooltip span {{
                background: #111827 !important;
                color: white !important;
                border: 1px solid #00eaff;
                padding: 12px !important;
                border-radius: 8px !important;
                font-size: 13px !important;
                line-height: 1.7 !important;
                min-width: 220px;
                max-width: 280px;
                white-space: normal !important;
            }}

            .pnlm-about-msg {{
                display: none !important;
            }}

        </style>

    </head>

    <body>

        <div id="panorama"></div>

        <script>

            const panoramaImage = {panorama_data};
            const hotspots = {hotspots_data};

            window.addEventListener("load", function() {{

                if (typeof pannellum === "undefined") {{

                    document.getElementById("panorama").innerText =
                        "Ошибка: не удалось загрузить библиотеку панорамы.";

                    return;
                }}

                pannellum.viewer("panorama", {{

                    type: "equirectangular",

                    panorama: panoramaImage,

                    autoLoad: true,

                    showControls: true,

                    showFullscreenCtrl: true,

                    showZoomCtrl: true,

                    mouseZoom: true,

                    compass: false,

                    hfov: 100,

                    minHfov: 40,

                    maxHfov: 120,

                    autoRotate: 0,

                    hotSpots: hotspots

                }});

            }});

        </script>

    </body>
    </html>
    """

    # ==========================================
    # 5. ВЫВОД ПАНОРАМЫ В STREAMLIT
    # ==========================================

    components.html(
        html_code,
        height=620,
        scrolling=False
    )

    # ==========================================
    # 6. ПОДСКАЗКА ПОЛЬЗОВАТЕЛЮ
    # ==========================================

    st.info(
        "Нажимайте на светящиеся точки на панораме, "
        "чтобы посмотреть техническую информацию "
        "об оборудовании. Используйте мышь для вращения "
        "и колесо для приближения."
    )
