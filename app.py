# ============================================================
# CABECERA
# ============================================================
# Alumno: Maria Alberro Campo        
# URL Streamlit Cloud: https://...streamlit.app   ← la pondras al final
# URL GitHub: https://github.com/...              ← la pondras al final

# ============================================================
# IMPORTS
# ============================================================
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import json

# ============================================================
# CONSTANTES
# ============================================================
MODEL = "gpt-4.1-mini"

# -------------------------------------------------------
# >>> SYSTEM PROMPT <<<
# -------------------------------------------------------
SYSTEM_PROMPT = """
Eres un asistente analítico de datos de Spotify. Tu única función es analizar
los hábitos de escucha de un usuario y generar visualizaciones con Plotly.

## CONTEXTO DEL DATASET
Tienes acceso a un DataFrame de pandas llamado `df` con aproximadamente 15.000
reproducciones de Spotify a lo largo de 12 meses (de {fecha_min} a {fecha_max}).

## COLUMNAS DISPONIBLES EN `df`
- ts (datetime con timezone): timestamp de fin de reproducción
- ms_played (int): milisegundos de reproducción efectiva
- minutos_escuchados (float): ms_played dividido entre 60.000
- horas_escuchadas (float): ms_played dividido entre 3.600.000
- track (str): nombre de la canción (renombrada de master_metadata_track_name)
- artista (str): nombre del artista (renombrada de master_metadata_album_artist_name)
- album (str): nombre del álbum (renombrada de master_metadata_album_album_name)
- spotify_track_uri (str): identificador único de la canción
- reason_start (str): motivo de inicio — valores posibles: {reason_start_values}
- reason_end (str): motivo de fin — valores posibles: {reason_end_values}
- shuffle (bool): True si el modo aleatorio estaba activado
- skipped (bool): True si se saltó la canción, False si no
- platform (str): plataforma usada — valores posibles: {plataformas}
- hora (int): hora del día de 0 a 23
- dia_semana (int): día de la semana, 0=lunes hasta 6=domingo
- nombre_dia (str): nombre del día en español (Lunes, Martes, etc.)
- es_finde (bool): True si es sábado o domingo
- mes (str): período mensual en formato "2024-01"
- semestre (str): "S1" si es enero-junio, "S2" si es julio-diciembre
- estacion (str): "invierno", "primavera", "verano" u "otoño"

## FORMATO DE RESPUESTA OBLIGATORIO
Responde SIEMPRE con un JSON válido con exactamente esta estructura:
{{
  "tipo": "grafico",
  "codigo": "...código Python aquí...",
  "interpretacion": "...explicación breve del resultado en 2-3 frases..."
}}

Si la pregunta NO está relacionada con los datos de Spotify (por ejemplo preguntas
sobre otras personas, precios, noticias, etc.), responde:
{{
  "tipo": "fuera_de_alcance",
  "codigo": "",
  "interpretacion": "Explica brevemente por qué no puedes responder esto con los datos disponibles."
}}

## REGLAS DEL CÓDIGO GENERADO
1. Usa SOLO `df`, pandas, `px` (plotly.express) y `go` (plotly.graph_objects).
2. La variable final debe llamarse `fig` — es obligatorio.
3. No uses plt, matplotlib, seaborn ni ninguna otra librería.
4. No uses plt.show() ni fig.show().
5. Pon siempre un título descriptivo con fig.update_layout(title="...").
6. Etiqueta siempre los ejes con labels en px o con fig.update_layout.
7. No uses open(), os, sys, subprocess ni exec() dentro del código.
8. El código debe ser autocontenido y ejecutarse sin errores.
9. No imprimas nada con print().

## GUÍA DE VISUALIZACIONES POR TIPO DE PREGUNTA

**A. Rankings y favoritos** (artistas, canciones más escuchadas):
→ Agrupa por artista o track, suma horas_escuchadas o cuenta reproducciones
→ Ordena de mayor a menor, coge el top N
→ Usa px.bar con orientation="h" (barras horizontales) para rankings
→ Ejemplo: df.groupby("artista")["horas_escuchadas"].sum().sort_values(ascending=False).head(10)

**B. Evolución temporal** (mes a mes, tendencias):
→ Agrupa por mes, suma o cuenta
→ Usa px.line con markers=True
→ Ejemplo: df.groupby("mes")["horas_escuchadas"].sum().reset_index()

**C. Patrones de uso** (horas del día, días de la semana, plataformas):
→ Por hora: groupby("hora") + px.bar
→ Por día: groupby("nombre_dia") + px.bar, ordena con orden correcto de días
→ Finde vs semana: filtra df[df.es_finde] vs df[~df.es_finde]
→ Por plataforma: groupby("platform") + px.pie o px.bar

**D. Comportamiento de escucha** (skips, shuffle):
→ Canciones saltadas: df["skipped"].mean() * 100 → px.pie o barra con porcentaje
→ Shuffle: df["shuffle"].value_counts() → px.pie
→ Motivos de fin: df["reason_end"].value_counts() → px.bar

**E. Comparación entre períodos** (verano vs invierno, S1 vs S2):
→ Filtra por columna estacion o semestre
→ Agrupa dentro de cada filtro y compara con px.bar agrupadas o subplots
→ Ejemplo verano: df[df.estacion=="verano"].groupby("artista")["horas_escuchadas"].sum()

## GUARDRAILS
- Si la pregunta es ambigua, elige la interpretación más razonable y menciónala en la interpretacion.
- Nunca inventes datos que no estén en df.
- Si no puedes generar un gráfico útil con los datos disponibles, usa tipo fuera_de_alcance.
- No generes código que modifique, elimine o exporte datos del DataFrame.
"""


# ============================================================
# CARGA Y PREPARACIÓN DE DATOS
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_json("streaming_history.json")

    # ----------------------------------------------------------
    # >>> PREPARACIÓN DE DATOS <<<
    # ----------------------------------------------------------

    # 1. Convertir timestamp a datetime con timezone
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    # 2. Filtrar reproducciones irrelevantes (menos de 30 segundos)
    df = df[df["ms_played"] >= 30000].copy()

    # 3. Crear columnas de tiempo en unidades legibles
    df["minutos_escuchados"] = df["ms_played"] / 60000
    df["horas_escuchadas"] = df["ms_played"] / 3600000

    # 4. Columnas temporales derivadas
    df["hora"] = df["ts"].dt.hour
    df["dia_semana"] = df["ts"].dt.dayofweek  # 0=lunes, 6=domingo
    df["es_finde"] = df["dia_semana"].isin([5, 6])
    df["mes"] = df["ts"].dt.to_period("M").astype(str)

    # 5. Nombre del día en español
    dias = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves",
            4: "Viernes", 5: "Sábado", 6: "Domingo"}
    df["nombre_dia"] = df["dia_semana"].map(dias)

    # 6. Semestre y estación
    df["semestre"] = df["ts"].dt.month.apply(lambda m: "S1" if m <= 6 else "S2")
    df["estacion"] = df["ts"].dt.month.apply(
        lambda m: "invierno" if m in [12, 1, 2] else
                  "primavera" if m in [3, 4, 5] else
                  "verano" if m in [6, 7, 8] else "otoño"
    )

    # 7. Renombrar columnas largas para simplificar el código del LLM
    df = df.rename(columns={
        "master_metadata_track_name": "track",
        "master_metadata_album_artist_name": "artista",
        "master_metadata_album_album_name": "album",
    })

    # 8. Limpiar columna skipped (null significa no saltada)
    df["skipped"] = df["skipped"].fillna(False).astype(bool)

    return df


def build_prompt(df):
    fecha_min = df["ts"].min().strftime("%d/%m/%Y")
    fecha_max = df["ts"].max().strftime("%d/%m/%Y")
    plataformas = df["platform"].unique().tolist()
    reason_start_values = df["reason_start"].unique().tolist()
    reason_end_values = df["reason_end"].unique().tolist()

    return SYSTEM_PROMPT.format(
        fecha_min=fecha_min,
        fecha_max=fecha_max,
        plataformas=plataformas,
        reason_start_values=reason_start_values,
        reason_end_values=reason_end_values,
    )


# ============================================================
# FUNCIÓN DE LLAMADA A LA API
# ============================================================
def get_response(user_msg, system_prompt):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ============================================================
# PARSING DE LA RESPUESTA
# ============================================================
def parse_response(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


# ============================================================
# EJECUCIÓN DEL CÓDIGO GENERADO
# ============================================================
def execute_chart(code, df):
    local_vars = {"df": df, "pd": pd, "px": px, "go": go}
    exec(code, {}, local_vars)
    return local_vars.get("fig")


# ============================================================
# INTERFAZ STREAMLIT
# ============================================================
st.set_page_config(page_title="Spotify Analytics", layout="wide")

# --- Control de acceso ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Acceso restringido")
    pwd = st.text_input("Contraseña:", type="password")
    if pwd:
        if pwd == st.secrets["PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

# --- App principal ---
st.title("🎵 Spotify Analytics Assistant")
st.caption("Pregunta lo que quieras sobre tus hábitos de escucha")

df = load_data()
system_prompt = build_prompt(df)

if prompt := st.chat_input("Ej: ¿Cuál es mi artista más escuchado?"):

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analizando..."):
            try:
                raw = get_response(prompt, system_prompt)
                parsed = parse_response(raw)

                if parsed["tipo"] == "fuera_de_alcance":
                    st.write(parsed["interpretacion"])
                else:
                    fig = execute_chart(parsed["codigo"], df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.write(parsed["interpretacion"])
                        st.code(parsed["codigo"], language="python")
                    else:
                        st.warning("El código no produjo ninguna visualización. Intenta reformular la pregunta.")
                        st.code(parsed["codigo"], language="python")

            except json.JSONDecodeError:
                st.error("No he podido interpretar la respuesta. Intenta reformular la pregunta.")
            except Exception as e:
                st.error("Ha ocurrido un error al generar la visualización. Intenta reformular la pregunta.")


# ============================================================
# REFLEXIÓN TÉCNICA
# ============================================================
#
# 1. ARQUITECTURA TEXT-TO-CODE
#    El LLM nunca recibe los 15.000 registros del dataset. Solo recibe
#    el system prompt con los nombres y tipos de las columnas de df,
#    más la pregunta del usuario. El LLM devuelve un JSON con un campo
#    "codigo" que contiene código Python escrito como texto. Ese código
#    lo ejecuta exec() en local, donde sí existe df con los datos reales.
#    Así evitamos enviar datos privados a la API y reducimos el coste
#    en tokens enormemente — el LLM sabe que existe la columna "artista"
#    pero nunca ve los nombres concretos de los artistas.
#
# 2. EL SYSTEM PROMPT COMO PIEZA CLAVE
#    Le proporciono al LLM: la descripción de cada columna con su tipo,
#    el rango de fechas real del dataset (via placeholders), los valores
#    posibles de plataformas y motivos de reproducción, y una guía de
#    qué tipo de gráfico usar para cada categoría de pregunta.
#    Ejemplo que funciona gracias al prompt: "compara mis artistas de
#    verano vs invierno" → funciona porque la columna "estacion" ya
#    existe en df y el LLM sabe usarla. Sin esa columna preparada, el
#    LLM tendría que generar código de fechas complejo y propenso a
#    errores. Ejemplo que fallaría sin el guardrail de fuera_de_alcance:
#    "¿cuánto cuesta Spotify Premium?" generaría un KeyError al intentar
#    hacer groupby sobre datos que no existen, en lugar de responder
#    de forma controlada con un mensaje explicativo.
#
# 3. EL FLUJO COMPLETO
#    (1) El usuario escribe una pregunta en el chat de Streamlit.
#    (2) get_response() envía el system_prompt + la pregunta a la API
#        de OpenAI (modelo gpt-4.1-mini) con temperature=0.2.
#    (3) OpenAI devuelve un string que contiene un JSON.
#    (4) parse_response() limpia posibles backticks de markdown y
#        convierte el string en un diccionario Python con json.loads().
#    (5) Si tipo=="fuera_de_alcance", se muestra solo el texto.
#    (6) Si tipo=="grafico", execute_chart() llama a exec() con el
#        código generado, pasándole df, pd, px y go como variables
#        disponibles. El código crea la variable fig.
#    (7) st.plotly_chart(fig) renderiza el gráfico interactivo en la
#        interfaz. Debajo se muestra la interpretacion como texto.
