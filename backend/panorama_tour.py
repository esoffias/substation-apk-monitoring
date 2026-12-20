from __future__ import annotations

import base64
import sqlite3

import streamlit as st
import streamlit.components.v1 as components

from config import BASE_DIR, DB_PATH

FRONTEND_DIR = BASE_DIR / "frontend"
ASSETS_DIR = FRONTEND_DIR / "assets"

HTML_PATH = FRONTEND_DIR / "panorama.html"
IMG_PATH = ASSETS_DIR / "pano1.jpg"
JS_PATH = ASSETS_DIR / "pannellum.js"
CSS_PATH = ASSETS_DIR / "pannellum.css"


def render_panorama_page(facility: str) -> None:
    st.markdown(
        f'<div class="section-heading">3D-осмотр подстанции · {facility}</div>',
        unsafe_allow_html=True,
    )

    missing = [
        p.name for p in [HTML_PATH, IMG_PATH, JS_PATH, CSS_PATH]
        if not p.exists()
    ]
    if missing:
        st.error(
            f"В папке {BASE_DIR} не хватает файлов: {', '.join(missing)}"
        )
        return

    current_a, voltage_v, temp_c = 15.0, 380.0, 60.0

    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        try:
            row = conn.execute(
                """
                SELECT current_a, voltage_v, temperature_c
                FROM telemetry
                WHERE facility = ?
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                (facility,),
            ).fetchone()
        finally:
            conn.close()

        if row:
            current_a, voltage_v, temp_c = row

    c1, c2, c3 = st.columns(3)
    c1.metric("Ток нагрузки", f"{current_a:.1f} А")
    c2.metric("Напряжение сети", f"{voltage_v:.1f} В")
    c3.metric("Температура", f"{temp_c:.1f} °C")

    img_b64 = base64.b64encode(IMG_PATH.read_bytes()).decode("utf-8")
    js_code = JS_PATH.read_text(encoding="utf-8")
    css_code = CSS_PATH.read_text(encoding="utf-8")
    html_code = HTML_PATH.read_text(encoding="utf-8")

    header_inject = (
        f"<style>{css_code}</style>\n"
        f"<script>\n{js_code}\n</script>\n"
    )
    html_code = header_inject + html_code

    image_data = f"data:image/webp;base64,{img_b64}"
    html_code = html_code.replace("/app/static/pano1.jpg", image_data)
    html_code = html_code.replace("/app/static/pano1.webp", image_data)

    html_code = (
        html_code
        .replace("{{TEMP}}", f"{temp_c:.1f}")
        .replace("{{CURRENT}}", f"{current_a:.1f}")
        .replace("{{VOLTAGE}}", f"{voltage_v:.1f}")
    )

    components.html(html_code, height=620)