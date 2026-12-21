
from pathlib import Path
import base64
import json

import streamlit as st
import streamlit.components.v1 as components


def render_panorama_page(facility: str):

    # Путь к изображению в корне проекта
    project_dir = Path(__file__).resolve().parent
    image_path = project_dir / "pano1.jpg"

    st.markdown(
        '<div class="section-heading">'
        '3D-ОСМОТР ПОДСТАНЦИИ'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"**Контролируемый объект:** {facility}")

    # Проверяем наличие изображения
    if not image_path.is_file():
        st.error(
            "Не найдена панорама pano1.jpg. "
            "Проверьте, что файл загружен в корень репозитория "
            "рядом с app.py и panorama_tour.py."
        )
        return

    # Читаем JPG и преобразуем в Base64
    with open(image_path, "rb") as image_file:
        image_data = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    image_uri = "data:image/jpeg;base64," + image_data

    # Безопасно передаём изображение в JavaScript
    panorama_data = json.dumps(image_uri)

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">

        <link
            rel="stylesheet"
            href="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.css"
        >

        <script
            src="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.js">
        </script>

        <style>
            html, body {{
                margin: 0;
                padding: 0;
                background: #03050a;
                overflow: hidden;
            }}

            #panorama {{
                width: 100%;
                height: 600px;
                border-radius: 12px;
                overflow: hidden;
                border: 1px solid #00eaff;
                box-shadow: 0 0 20px rgba(0, 234, 255, 0.15);
            }}
        </style>
    </head>

    <body>

        <div id="panorama"></div>

        <script>
            window.addEventListener("load", function() {{

                if (typeof pannellum === "undefined") {{
                    document.getElementById("panorama").innerText =
                        "Не удалось загрузить библиотеку 3D-просмотра.";
                    return;
                }}

                pannellum.viewer("panorama", {{

                    type: "equirectangular",

                    panorama: {panorama_data},

                    autoLoad: true,

                    showControls: true,

                    showFullscreenCtrl: true,

                    showZoomCtrl: true,

                    mouseZoom: true,

                    compass: false,

                    hfov: 100,

                    minHfov: 40,

                    maxHfov: 120,

                    autoRotate: 0

                }});

            }});
        </script>

    </body>
    </html>
    """

    components.html(
        html_code,
        height=620,
        scrolling=False
    )
