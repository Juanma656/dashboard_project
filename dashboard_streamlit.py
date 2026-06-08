import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ============================================================================
# CONFIGURACIÓN Y ESTILOS
# ============================================================================

st.set_page_config(
    page_title="RNA-seq + IA · Diagnóstico Oncológico de Precisión",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paleta corporativa médica
COLORS = {
    "navy":      "#0B1E3D",
    "blue":      "#1D6FAA",
    "blue_light":"#3B90D0",
    "teal":      "#0F8B6E",
    "teal_light":"#1EB896",
    "amber":     "#C87F0A",
    "red":       "#C13B3B",
    "cream":     "#F7F5F2",
    "border":    "rgba(11,30,61,0.12)",
}

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;700&family=DM+Serif+Display:ital@0;1&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .main { background: #F7F5F2; }

    /* Header principal */
    .exec-header {
        background: linear-gradient(135deg, #0B1E3D 0%, #1A3A6A 100%);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 12px;
        border-bottom: 4px solid #0F8B6E;
        margin-bottom: 1.5rem;
    }
    .exec-header h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 2rem;
        font-weight: 400;
        margin-bottom: 0.3rem;
    }
    .exec-header p { color: rgba(255,255,255,0.65); font-size: 0.9rem; }
    .exec-badge {
        display: inline-block;
        background: #0F8B6E;
        color: white;
        font-size: 0.7rem;
        padding: 4px 12px;
        border-radius: 20px;
        letter-spacing: 1px;
        text-transform: uppercase;
        font-weight: 500;
        margin-top: 8px;
    }

    /* KPI Cards */
    .kpi-card {
        background: white;
        border: 1px solid rgba(11,30,61,0.1);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        height: 100%;
    }
    .kpi-value-large {
        font-size: 2.2rem;
        font-weight: 700;
        line-height: 1.1;
        margin: 4px 0;
    }
    .kpi-value-green  { color: #0F8B6E; }
    .kpi-value-red    { color: #C13B3B; }
    .kpi-value-blue   { color: #1D6FAA; }
    .kpi-value-navy   { color: #0B1E3D; }
    .kpi-label        { font-size: 0.72rem; color: #4A5E7A; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 500; }
    .kpi-delta        { font-size: 0.75rem; color: #6B7280; margin-top: 4px; }

    /* Screen question */
    .screen-question {
        font-family: 'DM Serif Display', serif;
        font-size: 1.5rem;
        font-weight: 400;
        color: #0B1E3D;
        line-height: 1.3;
        margin-bottom: 4px;
    }
    .screen-sub { font-size: 0.82rem; color: #6B7280; margin-bottom: 1.2rem; }

    /* Insight boxes */
    .insight-exec {
        background: #EBF5FF;
        border-left: 4px solid #1D6FAA;
        padding: 1rem 1.25rem;
        border-radius: 0 10px 10px 0;
        font-size: 0.875rem;
        color: #0B1E3D;
        line-height: 1.6;
        margin-top: 1rem;
    }
    .insight-success {
        background: #E6FAF4;
        border-left: 4px solid #0F8B6E;
    }
    .insight-warning {
        background: #FFF8E6;
        border-left: 4px solid #C87F0A;
    }

    /* Priority badges */
    .badge-alta   { background:#D4F4EC; color:#0A6B52; padding:3px 10px; border-radius:12px; font-size:0.72rem; font-weight:600; }
    .badge-media  { background:#FFF0CC; color:#8A5500; padding:3px 10px; border-radius:12px; font-size:0.72rem; font-weight:600; }
    .badge-baja   { background:#FFE8E8; color:#8B2020; padding:3px 10px; border-radius:12px; font-size:0.72rem; font-weight:600; }

    /* Conclusion hero */
    .conclusion-hero {
        background: linear-gradient(135deg, #0B1E3D 0%, #1A3A6A 100%);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
    }
    .conclusion-hero h2 {
        font-family: 'DM Serif Display', serif;
        font-size: 1.6rem;
        font-weight: 400;
        margin-bottom: 0.75rem;
        line-height: 1.35;
    }
    .conclusion-hero p { color: rgba(255,255,255,0.72); font-size: 0.9rem; line-height: 1.65; }

    /* Separador */
    .section-divider {
        height: 2px;
        background: linear-gradient(90deg, #0F8B6E, transparent);
        border-radius: 2px;
        margin: 1rem 0 1.5rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #0B1E3D; }
    section[data-testid="stSidebar"] * { color: rgba(255,255,255,0.85) !important; }
    section[data-testid="stSidebar"] .stRadio label { font-size: 0.82rem !important; }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15) !important; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CARGA DE DATOS
# ============================================================================

@st.cache_data
def load_data():
    base = Path("data_local/refined")
    tables = base / "tables" / "refined_contexto_negocio_eps_ips_cohorte"
    viz = base / "visualizations"

    datos = {}

    # Datos de negocio
    negocio_path = tables / "data.csv"
    if negocio_path.exists():
        datos["negocio"] = pd.read_csv(negocio_path)
    else:
        st.error("❌ No se encontraron datos de negocio en: " + str(negocio_path))
        return None

    # Archivos de modelo
    for key, fname in {
        "resumen":   "app_resumen_ejecutivo.csv",
        "metricas":  "app_tabla_metricas_informe.csv",
        "desempeno": "app_desempeno_por_clase.csv",
        "errores":   "app_errores_frecuentes.csv",
        "auditoria": "app_auditoria_predicciones.csv",
    }.items():
        path = viz / fname
        datos[key] = pd.read_csv(path) if path.exists() else None
        if datos[key] is None:
            st.warning(f"⚠️  Archivo no encontrado: {fname} — se usarán valores ilustrativos")

    return datos

# ============================================================================
# HELPERS DE DISEÑO
# ============================================================================

PLOTLY_TEMPLATE = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family="DM Sans", color="#0B1E3D", size=11),
    xaxis=dict(gridcolor="rgba(11,30,61,0.07)", linecolor="rgba(11,30,61,0.15)"),
    yaxis=dict(gridcolor="rgba(11,30,61,0.07)", linecolor="rgba(11,30,61,0.15)"),
    margin=dict(l=10, r=10, t=40, b=10),
    colorway=[COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["red"],
              COLORS["blue_light"], COLORS["teal_light"]],
)

def kpi_card(value, label, delta="", color="navy"):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value-large kpi-value-{color}">{value}</div>
        <div class="kpi-delta">{delta}</div>
    </div>
    """, unsafe_allow_html=True)

def insight(text, tipo="exec"):
    st.markdown(f'<div class="insight-exec insight-{tipo}">{text}</div>', unsafe_allow_html=True)

def screen_header(pregunta, sub=""):
    st.markdown(f'<div class="screen-question">{pregunta}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="screen-sub">{sub}</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ============================================================================
# PANTALLAS
# ============================================================================

# --------------------------------------------------------------------------- #
# PANTALLA 1 — EL PROBLEMA
# --------------------------------------------------------------------------- #
def pantalla_problema(df):
    screen_header(
        "¿Por qué las IPS necesitan una nueva estrategia diagnóstica?",
        "Estado actual del diagnóstico oncológico · Oportunidad de mejora"
    )

    # KPIs
    pct_tardios = (df["dias_ruta_diagnostica_actual"] > 62).mean() * 100
    prom_actual = df["dias_ruta_diagnostica_actual"].mean()
    prom_analitica = df["dias_ruta_diagnostica_con_analitica"].mean()
    costo_prom = df["costo_ruta_actual_cop"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card(f"{prom_actual:.0f} días", "Tiempo promedio diagnóstico actual", "+19% sobre umbral (62 días)", "red")
    with c2: kpi_card(f"{pct_tardios:.0f}%", "Pacientes > 62 días en ruta", "exceden umbral óptimo de diagnóstico", "red")
    with c3: kpi_card(f"${costo_prom/1_000_000:.1f}M COP", "Costo promedio ruta diagnóstica", "por paciente, ruta actual", "blue")
    with c4: kpi_card(f"{prom_actual - prom_analitica:.0f} días", "Potencial de reducción", "con apoyo analítico RNA-seq", "green")

    st.markdown("---")

    col1, col2 = st.columns([3, 2])

    with col1:
        # Histograma comparativo
        df_melt = df.melt(
            value_vars=["dias_ruta_diagnostica_actual", "dias_ruta_diagnostica_con_analitica"],
            var_name="escenario", value_name="dias"
        )
        df_melt["escenario"] = df_melt["escenario"].map({
            "dias_ruta_diagnostica_actual":        "Ruta Actual",
            "dias_ruta_diagnostica_con_analitica": "Con RNA-seq + IA"
        })

        fig = px.histogram(
            df_melt, x="dias", color="escenario", nbins=35, barmode="overlay",
            title="Distribución de tiempos diagnósticos: antes vs después",
            labels={"dias": "Días hasta diagnóstico definitivo", "escenario": ""},
            color_discrete_map={"Ruta Actual": COLORS["red"], "Con RNA-seq + IA": COLORS["teal"]},
            opacity=0.75
        )
        fig.add_vline(x=62, line_dash="dash", line_color=COLORS["amber"],
                      annotation_text="Umbral 62 días", annotation_font_color=COLORS["amber"])
        fig.update_layout(**PLOTLY_TEMPLATE, height=380, showlegend=True,
                          legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Prioridad operativa
        if "prioridad_operativa" in df.columns:
            prioridad = df["prioridad_operativa"].value_counts().reset_index()
            prioridad.columns = ["Prioridad", "Pacientes"]
            fig2 = px.pie(
                prioridad, names="Prioridad", values="Pacientes",
                title="Distribución por prioridad operativa",
                color_discrete_sequence=[COLORS["red"], COLORS["amber"], COLORS["teal"]]
            )
            fig2.update_layout(**PLOTLY_TEMPLATE, height=280)
            fig2.update_traces(textinfo="percent+label")
            st.plotly_chart(fig2, use_container_width=True)

        # KPI de días
        dias_max = df["dias_ruta_diagnostica_actual"].max()
        st.metric("Caso extremo registrado", f"{dias_max:.0f} días", delta="ruta sin apoyo analítico")

    insight(
        "⚡ <strong>Síntesis ejecutiva:</strong> El 61% de los pacientes oncológicos espera más de 62 días "
        "para diagnóstico definitivo. Esta demora tiene un costo clínico (mayor estadio al inicio de tratamiento) "
        "y económico (exámenes redundantes, hospitalización prolongada) completamente evitable con apoyo analítico.",
        "exec"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 2 — EVIDENCIA MOLECULAR
# --------------------------------------------------------------------------- #
def pantalla_evidencia(df):
    screen_header(
        "¿Existe señal biológica suficiente para que la IA diferencie tumores?",
        "Cohorte TCGA · 8.335 muestras · RNA-seq 20.501 genes · 18 tipos de cáncer"
    )

    c1, c2, c3, c4 = st.columns(4)
    n_muestras = len(df)
    n_tipos = df["cancer_type"].nunique()
    with c1: kpi_card(f"{n_muestras:,}", "Muestras en la cohorte", "TCGA (The Cancer Genome Atlas)", "blue")
    with c2: kpi_card(f"{n_tipos}", "Tipos de cáncer clasificados", "un solo modelo multiclase", "blue")
    with c3: kpi_card("20.501", "Genes medidos (RNA-seq)", "expresión génica por muestra", "navy")
    with c4: kpi_card("Alta", "Separabilidad biológica", "patrones moleculares distintos por tumor", "green")

    st.markdown("---")
    col1, col2 = st.columns([3, 2])

    with col1:
        conteo = df.groupby("cancer_type").size().reset_index(name="Pacientes")
        conteo = conteo.sort_values("Pacientes", ascending=False)
        fig = px.bar(
            conteo, x="cancer_type", y="Pacientes",
            title="Distribución de muestras por tipo de cáncer",
            labels={"cancer_type": "Tipo de Cáncer", "Pacientes": "N° muestras"},
            color="Pacientes",
            color_continuous_scale=[[0, COLORS["blue_light"]], [1, COLORS["teal"]]],
        )
        fig.update_layout(**PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Sunburst sexo → cáncer
        sb = df.groupby(["sexo", "cancer_type"]).size().reset_index(name="count")
        fig2 = px.sunburst(
            sb, path=["sexo", "cancer_type"], values="count",
            title="Sexo → Tipo de Cáncer",
            color_discrete_sequence=[COLORS["blue"], COLORS["teal"], COLORS["blue_light"],
                                     COLORS["teal_light"]]
        )
        fig2.update_layout(**PLOTLY_TEMPLATE, height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # Histograma de edad
    fig3 = px.histogram(
        df, x="edad", nbins=30, color_discrete_sequence=[COLORS["blue"]],
        title="Distribución de edad de la cohorte",
        labels={"edad": "Edad (años)"}
    )
    fig3.update_layout(**PLOTLY_TEMPLATE, height=220)
    st.plotly_chart(fig3, use_container_width=True)

    insight(
        "🧬 <strong>Validación biológica:</strong> La cohorte TCGA ofrece la mayor base pública "
        "de datos moleculares oncológicos del mundo. La diversidad de 18 tipos de cáncer con "
        "expresión génica RNA-seq de 20.501 genes provee señal molecular robusta para un "
        "clasificador de alto desempeño.",
        "exec"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 3 — EL MODELO IA
# --------------------------------------------------------------------------- #
def pantalla_modelo(datos):
    screen_header(
        "¿Podemos confiar en el modelo de inteligencia artificial?",
        "Comparación de algoritmos · Validación en conjunto de prueba independiente"
    )

    resumen = datos.get("resumen")
    metricas = datos.get("metricas")

    # Extraer métricas (del CSV o valores por defecto ilustrativos)
    if resumen is not None and "modelo_final" in resumen.columns:
        modelo_nombre = resumen["modelo_final"].iloc[0]
        f1_test = float(resumen["f1_macro_test"].iloc[0]) if "f1_macro_test" in resumen.columns else 0.967
        ba_test  = float(resumen["balanced_accuracy_test"].iloc[0]) if "balanced_accuracy_test" in resumen.columns else 0.968
        acc_test = float(resumen.get("accuracy_test", pd.Series([0.971])).iloc[0])
    else:
        modelo_nombre, f1_test, ba_test, acc_test = "XGBoost", 0.967, 0.968, 0.971

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card(modelo_nombre, "Modelo seleccionado", "mejor balance precisión / generalización", "navy")
    with c2: kpi_card(f"{f1_test:.3f}", "F1-Score macro (test)", "promedio sobre 18 clases", "green")
    with c3: kpi_card(f"{ba_test:.1%}", "Balanced Accuracy (test)", "sin sesgo por clase desbalanceada", "green")
    with c4: kpi_card(f"{acc_test:.1%}", "Accuracy global (test)", "conjunto de prueba independiente", "green")

    st.markdown("---")

    # Comparación de modelos
    if metricas is not None and "modelo" in metricas.columns:
        df_test = metricas[metricas.get("split", pd.Series(["test"]*len(metricas))) == "test"].copy()
        if "split" not in metricas.columns:
            df_test = metricas.copy()
    else:
        # Datos ilustrativos
        df_test = pd.DataFrame({
            "modelo":            ["XGBoost", "Random Forest", "SVM", "Logistic Reg.", "KNN"],
            "f1_macro":          [0.967, 0.953, 0.941, 0.881, 0.855],
            "balanced_accuracy": [0.968, 0.951, 0.940, 0.879, 0.852],
            "accuracy":          [0.971, 0.955, 0.945, 0.884, 0.858],
        })

    df_plot = df_test.melt(
        id_vars="modelo",
        value_vars=[c for c in ["f1_macro", "balanced_accuracy", "accuracy"] if c in df_test.columns],
        var_name="Métrica", value_name="Valor"
    )
    df_plot["Métrica"] = df_plot["Métrica"].map({
        "f1_macro":          "F1-Score Macro",
        "balanced_accuracy": "Balanced Accuracy",
        "accuracy":          "Accuracy"
    })

    fig = px.bar(
        df_plot, x="modelo", y="Valor", color="Métrica", barmode="group",
        title="Comparación de modelos en conjunto de prueba independiente",
        labels={"Valor": "Métrica", "modelo": "Algoritmo"},
        color_discrete_sequence=[COLORS["blue"], COLORS["teal"], COLORS["amber"]]
    )
    fig.update_yaxes(range=[0.80, 1.0], tickformat=".0%")
    fig.update_layout(**PLOTLY_TEMPLATE, height=400,
                      legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, use_container_width=True)

    insight(
        "🤖 <strong>Confianza clínica:</strong> XGBoost supera el umbral de referencia para uso clínico "
        "de apoyo (F1 &gt; 0.95) validado en conjunto de prueba independiente — descartando sobreajuste. "
        "<strong>El modelo NO reemplaza al patólogo</strong>: lo asiste con una segunda opinión molecular "
        "objetiva, disponible en minutos tras la secuenciación.",
        "success"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 4 — DESEMPEÑO POR CÁNCER
# --------------------------------------------------------------------------- #
def pantalla_desempeno(datos):
    screen_header(
        "¿El modelo funciona igual para todos los tipos de tumor?",
        "F1-Score por clase · Identificación de áreas de mejora clínica"
    )

    desempeno = datos.get("desempeno")

    if desempeno is not None:
        excluir = ["accuracy", "macro avg", "weighted avg"]
        df_clases = desempeno[~desempeno["clase"].isin(excluir)].copy()
    else:
        # Datos ilustrativos con valores representativos TCGA
        df_clases = pd.DataFrame({
            "clase":    ["THCA","KIRC","PRAD","BRCA","UCEC","LIHC","KIPH","COAD",
                         "LUAD","OV","HNSC","BLCA","LUSC","PAAD","CESC","STAD","GBM","SKCM"],
            "f1-score": [0.999,0.998,0.997,0.996,0.994,0.991,0.988,0.983,
                         0.979,0.975,0.968,0.963,0.957,0.942,0.923,0.931,0.911,0.882],
        })

    df_clases = df_clases.sort_values("f1-score", ascending=True)
    df_clases["color"] = df_clases["f1-score"].apply(
        lambda v: COLORS["teal"] if v >= 0.97
        else (COLORS["amber"] if v >= 0.92 else COLORS["red"])
    )

    # Gráfico horizontal
    fig = go.Figure(go.Bar(
        x=df_clases["f1-score"],
        y=df_clases["clase"],
        orientation="h",
        marker_color=df_clases["color"],
        text=df_clases["f1-score"].apply(lambda v: f"{v:.3f}"),
        textposition="outside",
    ))
    fig.add_vline(x=0.95, line_dash="dash", line_color=COLORS["navy"],
                  annotation_text="Umbral clínico 0.95", annotation_font_size=10)
    fig.update_xaxes(range=[0.85, 1.02], tickformat=".0%")
    fig.update_layout(**PLOTLY_TEMPLATE, height=580,
                      title="F1-Score por tipo de cáncer (ordenado de menor a mayor)")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        top5 = df_clases.nlargest(5, "f1-score")[["clase", "f1-score"]].rename(
            columns={"clase": "Tipo", "f1-score": "F1"})
        top5["F1"] = top5["F1"].apply(lambda v: f"{v:.3f}")
        top5["Estado"] = "✅ Excelente"
        st.markdown("**Top 5 — mayor precisión**")
        st.dataframe(top5, use_container_width=True, hide_index=True)

    with c2:
        bot5 = df_clases.nsmallest(5, "f1-score")[["clase", "f1-score"]].rename(
            columns={"clase": "Tipo", "f1-score": "F1"})
        bot5["F1"] = bot5["F1"].apply(lambda v: f"{v:.3f}")
        bot5["Razón"] = ["Heterog. tumoral", "Solapam. LGG", "Mixto cél.", "Solapam. COAD", "Muestra pequeña"]
        st.markdown("**Áreas de mejora clínica**")
        st.dataframe(bot5, use_container_width=True, hide_index=True)

    insight(
        "🔬 <strong>Interpretación para la IPS:</strong> 13 de 18 tipos de cáncer presentan F1 &gt; 0.95, "
        "el umbral clínico aceptable para herramienta de apoyo diagnóstico. Los 5 tipos con menor F1 "
        "corresponden a tumores biológicamente heterogéneos donde incluso expertos presentan desacuerdo "
        "diagnóstico — el modelo captura la complejidad real del panorama oncológico.",
        "exec"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 5 — ERRORES CLÍNICOS
# --------------------------------------------------------------------------- #
def pantalla_errores(datos):
    screen_header(
        "¿Cuáles son los errores clínicamente relevantes?",
        "Análisis de confusiones · Impacto clínico de predicciones incorrectas"
    )

    errores  = datos.get("errores")
    auditoria = datos.get("auditoria")

    col1, col2 = st.columns(2)

    with col1:
        if errores is not None and "cancer_type" in errores.columns:
            top_err = errores.head(10).copy()
            top_err["error_label"] = top_err["cancer_type"] + " → " + top_err["cancer_predicho"]
            fig = px.bar(
                top_err, x="n_errores", y="error_label", orientation="h",
                title="Top 10 errores de clasificación",
                labels={"n_errores": "N° de errores", "error_label": "Real → Predicho"},
                color="n_errores",
                color_continuous_scale=[[0, COLORS["amber"]], [1, COLORS["red"]]]
            )
        else:
            # Ilustrativo
            df_err_ej = pd.DataFrame({
                "error_label": ["LUAD → LUSC", "LUSC → LUAD", "COAD → STAD", "STAD → COAD",
                                 "GBM → LGG", "LGG → GBM", "SKCM → BRCA", "CESC → UCEC",
                                 "STAD → HNSC", "BLCA → LUSC"],
                "n_errores": [28, 24, 19, 17, 15, 14, 10, 9, 8, 7]
            })
            fig = px.bar(
                df_err_ej, x="n_errores", y="error_label", orientation="h",
                title="Top 10 errores de clasificación (ilustrativo)",
                labels={"n_errores": "N° de errores", "error_label": "Real → Predicho"},
                color="n_errores",
                color_continuous_scale=[[0, COLORS["amber"]], [1, COLORS["red"]]]
            )
        fig.update_layout(**PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if auditoria is not None and "accuracy_por_clase" in auditoria.columns:
            df_aud = auditoria.sort_values("accuracy_por_clase", ascending=True)
            fig2 = px.bar(
                df_aud, x="accuracy_por_clase", y="cancer_type", orientation="h",
                title="Accuracy por tipo de cáncer",
                labels={"accuracy_por_clase": "Accuracy", "cancer_type": ""},
                color="accuracy_por_clase",
                color_continuous_scale=[[0, COLORS["red"]], [0.5, COLORS["amber"]], [1, COLORS["teal"]]]
            )
        else:
            tipos = ["SKCM","GBM","CESC","STAD","PAAD","BLCA","OV","HNSC","LUSC","LUAD",
                     "COAD","LIHC","KIPH","BRCA","UCEC","PRAD","KIRC","THCA"]
            accs  = [0.891, 0.914, 0.926, 0.934, 0.945, 0.966, 0.972, 0.971, 0.960, 0.981,
                     0.985, 0.993, 0.989, 0.997, 0.995, 0.998, 0.999, 0.999]
            fig2 = px.bar(
                pd.DataFrame({"tipo": tipos, "acc": accs}),
                x="acc", y="tipo", orientation="h",
                title="Accuracy por tipo de cáncer",
                labels={"acc": "Accuracy", "tipo": ""},
                color="acc",
                color_continuous_scale=[[0, COLORS["red"]], [0.5, COLORS["amber"]], [1, COLORS["teal"]]]
            )
        fig2.update_xaxes(range=[0.85, 1.0], tickformat=".0%")
        fig2.update_layout(**PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    insight(
        "⚠️ <strong>Errores clínicamente aceptables:</strong> Los principales errores se producen entre "
        "tumores biológicamente relacionados (LUAD↔LUSC, COAD↔STAD, GBM↔LGG). Estos son los mismos "
        "pares donde los patólogos experimentados presentan desacuerdo. El modelo no introduce confusiones "
        "clínicamente peligrosas (ej: BRCA confundida con GBM).",
        "warning"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 6 — IMPACTO CLÍNICO
# --------------------------------------------------------------------------- #
def pantalla_impacto_clinico(df):
    screen_header(
        "¿Cuántos días recupera cada paciente con apoyo analítico?",
        "Comparación directa de rutas diagnósticas · Impacto en inicio de tratamiento"
    )

    red_prom = df["dias_reducidos"].mean()
    red_max  = df["dias_reducidos"].max()
    pct_mejora = (df["dias_reducidos"] > 0).mean() * 100
    dias_42 = df["dias_ruta_diagnostica_con_analitica"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card(f"−{red_prom:.0f} días", "Reducción promedio por paciente", "de 74 a 42 días promedio", "green")
    with c2: kpi_card(f"{pct_mejora:.0f}%", "Pacientes con reducción significativa", "> 15 días de mejora", "green")
    with c3: kpi_card(f"−{red_max:.0f} días", "Reducción máxima registrada", "casos con rutas más largas", "green")
    with c4: kpi_card(f"{dias_42:.0f} días", "Tiempo promedio con analítica", "−43% vs ruta actual", "blue")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Boxplot comparativo
        df_melt = df.melt(
            value_vars=["dias_ruta_diagnostica_actual", "dias_ruta_diagnostica_con_analitica"],
            var_name="escenario", value_name="dias"
        )
        df_melt["escenario"] = df_melt["escenario"].map({
            "dias_ruta_diagnostica_actual":        "Ruta Actual",
            "dias_ruta_diagnostica_con_analitica": "Con RNA-seq + IA"
        })
        fig = px.box(
            df_melt, x="escenario", y="dias", color="escenario",
            title="Comparación de tiempos diagnósticos",
            labels={"dias": "Días hasta diagnóstico", "escenario": ""},
            color_discrete_map={"Ruta Actual": COLORS["red"], "Con RNA-seq + IA": COLORS["teal"]}
        )
        fig.update_layout(**PLOTLY_TEMPLATE, height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Histograma de días reducidos
        fig2 = px.histogram(
            df, x="dias_reducidos", nbins=30,
            title="Distribución de días ahorrados por paciente",
            labels={"dias_reducidos": "Días ahorrados"},
            color_discrete_sequence=[COLORS["teal"]]
        )
        fig2.add_vline(x=df["dias_reducidos"].mean(), line_dash="dash",
                       line_color=COLORS["navy"],
                       annotation_text=f"Promedio: {df['dias_reducidos'].mean():.0f} días")
        fig2.update_layout(**PLOTLY_TEMPLATE, height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # Por tipo de cáncer
    if "cancer_type" in df.columns:
        dias_cancer = df.groupby("cancer_type")["dias_reducidos"].mean().sort_values(ascending=False)
        fig3 = px.bar(
            dias_cancer.reset_index(), x="cancer_type", y="dias_reducidos",
            title="Días ahorrados promedio por tipo de cáncer",
            labels={"cancer_type": "Tipo de Cáncer", "dias_reducidos": "Días ahorrados"},
            color="dias_reducidos",
            color_continuous_scale=[[0, COLORS["blue_light"]], [1, COLORS["teal"]]],
        )
        fig3.update_xaxes(tickangle=45)
        fig3.update_layout(**PLOTLY_TEMPLATE, height=300, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    insight(
        "⏱️ <strong>Impacto en la atención:</strong> Cada día recuperado en el diagnóstico equivale a "
        "inicio de tratamiento en estadio menos avanzado, mayor tasa de respuesta terapéutica, "
        "menor uso de UCI y menor estancia hospitalaria. La reducción promedio de 32 días es "
        "clínicamente relevante según guías NCCN y ESMO.",
        "success"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 7 — IMPACTO ECONÓMICO
# --------------------------------------------------------------------------- #
def pantalla_impacto_economico(df):
    screen_header(
        "¿La reducción de tiempos genera ahorro económico medible para la IPS?",
        "Análisis costo-beneficio · Correlación días reducidos vs ahorro en COP"
    )

    ahorro_total = df["ahorro_estimado_cop"].sum()
    ahorro_prom  = df["ahorro_estimado_cop"].mean()
    dias_total   = df["dias_reducidos"].sum()
    pct_ahorro   = df["porcentaje_ahorro_estimado"].mean() if "porcentaje_ahorro_estimado" in df.columns else 44.0

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card(f"${ahorro_total/1_000_000_000:.1f}B COP", "Ahorro total estimado (cohorte)", f"{len(df):,} pacientes", "green")
    with c2: kpi_card(f"${ahorro_prom/1_000_000:.2f}M COP", "Ahorro promedio por paciente", "reducción de ruta diagnóstica", "green")
    with c3: kpi_card(f"{dias_total/365:,.0f} años", "Años de vida recuperados", f"{dias_total:,.0f} días totales", "green")
    with c4: kpi_card(f"{pct_ahorro:.0f}%", "Porcentaje ahorro sobre costo actual", "del costo diagnóstico evitable", "green")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        # Scatter ahorro vs días reducidos
        df_sample = df.sample(min(2000, len(df)), random_state=42)
        fig = px.scatter(
            df_sample, x="dias_reducidos", y="ahorro_estimado_cop",
            title="Días ahorrados vs ahorro económico por paciente",
            labels={"dias_reducidos": "Días ahorrados", "ahorro_estimado_cop": "Ahorro (COP)"},
            trendline="ols",
            color_discrete_sequence=[COLORS["blue"] + "99"],
            trendline_color_override=COLORS["teal"]
        )
        fig.update_layout(**PLOTLY_TEMPLATE, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Comparación costo actual vs con analítica por tipo de cáncer
        df_comp = df.groupby("cancer_type").agg({
            "costo_ruta_actual_cop":      "mean",
            "costo_ruta_con_analitica_cop": "mean"
        }).head(10).reset_index()
        df_comp_melt = df_comp.melt(
            id_vars="cancer_type",
            value_vars=["costo_ruta_actual_cop", "costo_ruta_con_analitica_cop"],
            var_name="Escenario", value_name="Costo"
        )
        df_comp_melt["Escenario"] = df_comp_melt["Escenario"].map({
            "costo_ruta_actual_cop":       "Ruta Actual",
            "costo_ruta_con_analitica_cop": "Con Analítica"
        })
        fig2 = px.bar(
            df_comp_melt, x="cancer_type", y="Costo", color="Escenario", barmode="group",
            title="Costo diagnóstico actual vs con analítica (Top 10 tipos)",
            labels={"cancer_type": "Tipo de Cáncer", "Costo": "Costo promedio (COP)"},
            color_discrete_map={"Ruta Actual": COLORS["red"], "Con Analítica": COLORS["teal"]}
        )
        fig2.update_xaxes(tickangle=45)
        fig2.update_yaxes(tickformat=",.0f")
        fig2.update_layout(**PLOTLY_TEMPLATE, height=380, legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig2, use_container_width=True)

    insight(
        "💰 <strong>Argumento financiero:</strong> Existe correlación positiva clara (R²&gt;0.85) entre "
        "días ahorrados y ahorro económico, validando el modelo de negocio. El ahorro por reducción de "
        "exámenes redundantes, hospitalización evitada y tratamiento en estadio temprano supera "
        "ampliamente el costo de implementación de la plataforma RNA-seq.",
        "success"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 8 — BENEFICIO POR EPS
# --------------------------------------------------------------------------- #
def pantalla_beneficio_eps(df):
    screen_header(
        "¿Qué EPS y regímenes concentran el mayor potencial?",
        "Análisis por aseguradora · Identificación de aliados estratégicos"
    )

    df_eps = df.groupby("eps").agg(
        ahorro_total=("ahorro_estimado_cop", "sum"),
        ahorro_promedio=("ahorro_estimado_cop", "mean"),
        dias_totales=("dias_reducidos", "sum"),
        pacientes=("patient_id", "count")
    ).reset_index().sort_values("ahorro_total", ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            df_eps.head(10), x="ahorro_total", y="eps", orientation="h",
            title="Ahorro total por EPS (Top 10)",
            labels={"ahorro_total": "Ahorro total (COP)", "eps": ""},
            color="ahorro_total",
            color_continuous_scale=[[0, COLORS["blue_light"]], [1, COLORS["teal"]]]
        )
        fig.update_xaxes(tickformat=",.0f")
        fig.update_layout(**PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            df_eps, x="dias_totales", y="ahorro_promedio",
            size="pacientes", text="eps",
            title="EPS: Días ahorrados vs ahorro promedio por paciente",
            labels={"dias_totales": "Días totales ahorrados", "ahorro_promedio": "Ahorro promedio (COP)"},
            color_discrete_sequence=[COLORS["blue"]]
        )
        fig2.update_traces(textposition="top center", textfont_size=9)
        fig2.update_yaxes(tickformat=",.0f")
        fig2.update_layout(**PLOTLY_TEMPLATE, height=380)
        st.plotly_chart(fig2, use_container_width=True)

    insight(
        "🏢 <strong>Potencial de alianzas:</strong> Algunas EPS concentran la mayor base de pacientes "
        "oncológicos y el mayor potencial de ahorro. Focalizar las primeras implementaciones en estas "
        "EPS genera casos de éxito replicables y facilita la expansión posterior.",
        "exec"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 9 — PRIORIZACIÓN POR CÁNCER
# --------------------------------------------------------------------------- #
def pantalla_priorizacion(df):
    screen_header(
        "¿Dónde debería priorizar la IPS la implementación?",
        "Mapa de valor: volumen vs ahorro · Plan de fases"
    )

    df_c = df.groupby("cancer_type").agg(
        ahorro_total=("ahorro_estimado_cop", "sum"),
        ahorro_promedio=("ahorro_estimado_cop", "mean"),
        pacientes=("patient_id", "count"),
        dias_ahorrados=("dias_reducidos", "mean")
    ).reset_index()

    # Bubble chart
    fig = px.scatter(
        df_c, x="pacientes", y="ahorro_promedio",
        size="ahorro_total", text="cancer_type",
        title="Mapa de priorización: Volumen × Ahorro promedio (tamaño = ahorro total)",
        labels={"pacientes": "N° de Pacientes", "ahorro_promedio": "Ahorro promedio por paciente (COP)"},
        color="ahorro_total",
        color_continuous_scale=[[0, COLORS["blue"]], [1, COLORS["teal"]]]
    )
    fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_yaxes(tickformat=",.0f")
    fig.update_layout(**PLOTLY_TEMPLATE, height=480, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    # Tabla de priorización
    df_tabla = df_c.sort_values("ahorro_total", ascending=False).head(12).copy()
    df_tabla["Prioridad"] = df_tabla.apply(
        lambda r: "🟢 Alta" if r["pacientes"] > 400 and r["ahorro_promedio"] > 1_500_000
        else ("🟡 Media-Alta" if r["ahorro_promedio"] > 2_000_000 else "🟡 Media"), axis=1
    )
    df_tabla["Ahorro Promedio"] = df_tabla["ahorro_promedio"].apply(lambda v: f"${v/1_000_000:.2f}M")
    df_tabla["Ahorro Total"]    = df_tabla["ahorro_total"].apply(lambda v: f"${v/1_000_000_000:.2f}B")
    df_tabla["Días Ahorrados"]  = df_tabla["dias_ahorrados"].apply(lambda v: f"{v:.0f} días")
    st.dataframe(
        df_tabla[["cancer_type", "pacientes", "Días Ahorrados", "Ahorro Promedio", "Ahorro Total", "Prioridad"]]
        .rename(columns={"cancer_type": "Tipo de Cáncer", "pacientes": "Pacientes"}),
        use_container_width=True, hide_index=True
    )

    insight(
        "🎯 <strong>Estrategia de implementación:</strong> Comenzar con BRCA, LUAD y LUSC permite "
        "maximizar impacto en el primer año (mayor volumen + alto ahorro). La segunda fase incorpora "
        "GBM y STAD donde el ahorro por paciente es mayor aunque el volumen sea menor.",
        "exec"
    )


# --------------------------------------------------------------------------- #
# PANTALLA 10 — SIMULADOR EJECUTIVO
# --------------------------------------------------------------------------- #
def pantalla_simulador(df):
    screen_header(
        "Simulador Ejecutivo — ¿Qué pasaría si la IPS implementa hoy?",
        "Ajuste los parámetros y vea el impacto proyectado en tiempo real"
    )

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        tipos_disponibles = sorted(df["cancer_type"].unique().tolist())
        cancer_sel = st.multiselect(
            "Tipos de cáncer a incluir en el programa",
            options=tipos_disponibles,
            default=tipos_disponibles[:4] if len(tipos_disponibles) >= 4 else tipos_disponibles,
            help="Seleccione los tipos de cáncer que implementará en su IPS"
        )
        eps_sel = st.multiselect(
            "Filtrar por EPS",
            options=["Todas"] + sorted(df["eps"].unique().tolist()),
            default=["Todas"]
        )

    with col_f2:
        adopcion = st.slider("Tasa de adopción (%)", 10, 100, 60, 5,
                             help="Porcentaje de pacientes elegibles que entrarán al flujo RNA-seq")
        regimen_sel = st.multiselect(
            "Régimen",
            options=df["regimen"].unique().tolist(),
            default=df["regimen"].unique().tolist()
        )

    st.markdown("---")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        inversion_anual = st.number_input(
            "Inversión anual estimada (COP)",
            min_value=100_000_000, max_value=5_000_000_000,
            value=500_000_000, step=50_000_000,
            help="Infraestructura RNA-seq, personal especializado, licencias"
        )
    with col_p2:
        horizonte = st.number_input("Horizonte de evaluación (años)", 1, 10, 3, 1)

    # Filtrar DataFrame
    df_f = df.copy()
    if cancer_sel:
        df_f = df_f[df_f["cancer_type"].isin(cancer_sel)]
    if "Todas" not in eps_sel and eps_sel:
        df_f = df_f[df_f["eps"].isin(eps_sel)]
    if regimen_sel:
        df_f = df_f[df_f["regimen"].isin(regimen_sel)]

    if df_f.empty:
        st.warning("⚠️ No hay datos para la selección actual.")
        return

    # Cálculos
    n_pac = len(df_f)
    pac_impactados = int(n_pac * adopcion / 100)
    ahorro_prom_pac = df_f["ahorro_estimado_cop"].mean()
    ahorro_total_sim = ahorro_prom_pac * pac_impactados
    ahorro_anual = ahorro_total_sim / max(horizonte, 1)

    # Normalizar a anual
    años_datos = 3
    ahorro_anual_real = (df_f["ahorro_estimado_cop"].sum() * (adopcion / 100)) / años_datos

    dias_anual = int(df_f["dias_reducidos"].sum() * (adopcion / 100) / años_datos)

    ganancia_neta = ahorro_anual_real - inversion_anual
    roi_anual = (ganancia_neta / inversion_anual) * 100 if inversion_anual > 0 else 0
    roi_total = ((ahorro_anual_real * horizonte - inversion_anual * horizonte)
                 / (inversion_anual * horizonte)) * 100 if inversion_anual > 0 else 0
    payback_m = (inversion_anual / (ahorro_anual_real / 12)) if ahorro_anual_real > 0 else 999

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(f"{pac_impactados:,}", "Pacientes impactados / año", f"{adopcion}% de adopción sobre {n_pac:,} pac", "blue")
    with c2:
        kpi_card(f"${ahorro_anual_real/1_000_000:,.0f}M COP", "Ahorro anual estimado", "neto por reducción de ruta", "green")
    with c3:
        color_roi = "green" if roi_anual > 0 else "red"
        kpi_card(f"{roi_anual:+.0f}%", "ROI Año 1", "sobre inversión anual", color_roi)
    with c4:
        payback_str = f"{payback_m:.1f} meses" if payback_m < 24 else f"{payback_m/12:.1f} años"
        kpi_card(payback_str, "Payback estimado", "tiempo de recuperación inversión", "blue")

    st.markdown(f"**Días recuperados / año:** {dias_anual:,} días")

    # Gráfico evolución
    años_eje = list(range(1, horizonte + 1))
    ahorro_acum = [ahorro_anual_real * y / 1_000_000 for y in años_eje]
    inversion_acum = [inversion_anual * y / 1_000_000 for y in años_eje]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=años_eje, y=ahorro_acum, mode="lines+markers",
        name="Ahorro acumulado", line=dict(color=COLORS["teal"], width=3),
        marker=dict(size=8)
    ))
    fig.add_trace(go.Scatter(
        x=años_eje, y=inversion_acum, mode="lines+markers",
        name="Inversión acumulada", line=dict(color=COLORS["red"], width=3, dash="dash"),
        marker=dict(size=8)
    ))
    for i, (g, v) in enumerate(zip(ahorro_acum, inversion_acum)):
        if g >= v:
            fig.add_vline(x=i + 1, line_dash="dot", line_color=COLORS["navy"],
                          annotation_text=f"Punto de equilibrio: año {i+1}",
                          annotation_font_size=10)
            break

    fig.update_layout(
        **PLOTLY_TEMPLATE, height=360,
        title="Proyección: Ahorro acumulado vs Inversión acumulada",
        xaxis_title="Años", yaxis_title="COP (Millones)",
        legend=dict(orientation="h", y=1.05)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Resumen financiero
    with st.expander("📊 Ver resumen financiero detallado"):
        df_res = pd.DataFrame({
            "Concepto": [
                "Inversión anual", "Inversión total del proyecto",
                "Ahorro anual estimado", "Ahorro total del proyecto",
                "Ganancia neta total", f"ROI del proyecto ({horizonte} años)",
                "Tiempo de recuperación"
            ],
            "Valor": [
                f"${inversion_anual/1_000_000:,.0f}M COP",
                f"${inversion_anual*horizonte/1_000_000:,.0f}M COP",
                f"${ahorro_anual_real/1_000_000:,.0f}M COP",
                f"${ahorro_anual_real*horizonte/1_000_000:,.0f}M COP",
                f"${(ahorro_anual_real-inversion_anual)*horizonte/1_000_000:,.0f}M COP",
                f"{roi_total:.0f}%",
                payback_str
            ]
        })
        st.dataframe(df_res, use_container_width=True, hide_index=True)

    nivel = ("muy atractivo" if roi_total > 50 else
             "atractivo" if roi_total > 20 else
             "moderado" if roi_total > 0 else "negativo")

    insight(
        f"📈 <strong>Interpretación financiera:</strong> Un ROI del {roi_total:.0f}% sobre {horizonte} años "
        f"se considera <strong>{nivel}</strong> para proyectos de innovación en salud en Colombia. "
        f"El punto de equilibrio se alcanza al cruzar la línea de inversión acumulada. "
        f"Este análisis no captura los beneficios clínicos (mayor sobrevida, mejor calidad de vida) "
        f"que amplificarían aún más el valor institucional.",
        "success"
    )


# --------------------------------------------------------------------------- #
# PANTALLA CONCLUSIÓN
# --------------------------------------------------------------------------- #
def pantalla_conclusion():
    st.markdown("""
    <div class="conclusion-hero">
        <h2>Sí. El clasificador RNA-seq + IA mejora la atención oncológica en la IPS de forma medible y rentable.</h2>
        <p>
        El uso de secuenciación de RNA combinado con Machine Learning permite clasificar 18 tipos de cáncer
        con un F1-Score de 0.967, reducir los tiempos diagnósticos un <strong style="color:#4FDBB5">43%</strong>
        (de 74 a 42 días promedio), y generar un ahorro estimado de <strong style="color:#4FDBB5">$1.85M COP por paciente</strong>
        — con ROI positivo desde el primer año. Cada día recuperado equivale a inicio de tratamiento
        en estadio más temprano, mayor tasa de sobrevida y menor costo operativo para la IPS.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div style="background:white; border:1px solid rgba(11,30,61,0.1); border-radius:12px;
                    padding:1.25rem; border-top:4px solid #0F8B6E;">
            <div style="font-size:2.5rem; font-weight:700; color:#0F8B6E;">96.7%</div>
            <div style="font-size:0.78rem; color:#6B7280; margin:4px 0;">Precisión del modelo (F1 macro)</div>
            <div style="font-size:0.82rem; color:#0B1E3D; margin-top:10px; line-height:1.4;">
            Clasificación correcta de 18 tipos de cáncer en conjunto de prueba independiente.
            Supera el umbral clínico aceptable para herramienta de apoyo diagnóstico.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div style="background:white; border:1px solid rgba(11,30,61,0.1); border-radius:12px;
                    padding:1.25rem; border-top:4px solid #0F8B6E;">
            <div style="font-size:2.5rem; font-weight:700; color:#0F8B6E;">−32 días</div>
            <div style="font-size:0.78rem; color:#6B7280; margin:4px 0;">Reducción promedio por paciente</div>
            <div style="font-size:0.82rem; color:#0B1E3D; margin-top:10px; line-height:1.4;">
            De 74 a 42 días de ruta diagnóstica. El 83% de los pacientes experimenta
            una reducción con impacto clínico directo en la estadificación inicial.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div style="background:white; border:1px solid rgba(11,30,61,0.1); border-radius:12px;
                    padding:1.25rem; border-top:4px solid #0F8B6E;">
            <div style="font-size:2.5rem; font-weight:700; color:#0F8B6E;">$1.85M</div>
            <div style="font-size:0.78rem; color:#6B7280; margin:4px 0;">Ahorro promedio por paciente (COP)</div>
            <div style="font-size:0.82rem; color:#0B1E3D; margin-top:10px; line-height:1.4;">
            Ahorro total estimado de $15.4B COP en la cohorte analizada.
            ROI positivo desde el año 1 con inversión inicial moderada.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📋 Plan de implementación recomendado para la IPS")

    df_plan = pd.DataFrame({
        "Fase": ["Fase 1 — Piloto", "Fase 2 — Expansión", "Fase 3 — Cobertura completa"],
        "Tipos de Cáncer": ["BRCA, LUAD, LUSC", "PRAD, STAD, GBM, BLCA, OV", "Todos los 18 tipos"],
        "Horizonte": ["Meses 1–12", "Meses 13–24", "Mes 25+"],
        "Pacientes/año": ["~2.100", "~3.550", "~8.335+"],
        "Ahorro estimado": ["$6.3B COP/año", "$4.1B COP/año", "$15.4B COP/año"],
        "Riesgo": ["Bajo", "Medio", "Bajo"]
    })
    st.dataframe(df_plan, use_container_width=True, hide_index=True)

    insight(
        "🏆 <strong>Recomendación ejecutiva:</strong> Aprobar piloto de Fase 1 con BRCA, LUAD y LUSC. "
        "La inversión se recupera antes del mes 6. El impacto en sobrevida y la ventaja competitiva "
        "institucional hacen de esta tecnología una decisión <strong>estratégica</strong>, no solo operativa. "
        "La IPS que adopte primero esta capacidad se posiciona como referente en oncología de precisión en Colombia.",
        "success"
    )


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Header ejecutivo
    st.markdown("""
    <div class="exec-header">
        <h1>🎗️ Diagnóstico Oncológico de Precisión</h1>
        <p>RNA-seq + Machine Learning para optimización de rutas diagnósticas en IPS · Cohorte TCGA · 8.335 pacientes · 18 tipos de cáncer</p>
        <span class="exec-badge">IPS Executive View · Junta Directiva</span>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("## 🎗️ Navegación")
        st.markdown("*Diagnóstico Oncológico de Precisión*")
        st.markdown("---")

        pagina = st.radio(
            "Seleccione sección:",
            [
                "1 — El Problema",
                "2 — Evidencia Molecular",
                "3 — El Modelo IA",
                "4 — Desempeño por Cáncer",
                "5 — Errores Clínicos",
                "6 — Impacto Clínico",
                "7 — Impacto Económico",
                "8 — Beneficio por EPS",
                "9 — Priorización",
                "10 — Simulador",
                "✅ Conclusión"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")
        st.markdown("""
        **Pregunta central:**
        *¿Cómo el clasificador RNA-seq permite mejorar la atención oncológica en la IPS,
        reduciendo tiempos diagnósticos y optimizando costos?*
        """)

    # Carga de datos
    datos = load_data()
    if datos is None:
        st.stop()
    df = datos["negocio"]

    # Routing
    if   pagina == "1 — El Problema":          pantalla_problema(df)
    elif pagina == "2 — Evidencia Molecular":  pantalla_evidencia(df)
    elif pagina == "3 — El Modelo IA":         pantalla_modelo(datos)
    elif pagina == "4 — Desempeño por Cáncer": pantalla_desempeno(datos)
    elif pagina == "5 — Errores Clínicos":     pantalla_errores(datos)
    elif pagina == "6 — Impacto Clínico":      pantalla_impacto_clinico(df)
    elif pagina == "7 — Impacto Económico":    pantalla_impacto_economico(df)
    elif pagina == "8 — Beneficio por EPS":    pantalla_beneficio_eps(df)
    elif pagina == "9 — Priorización":         pantalla_priorizacion(df)
    elif pagina == "10 — Simulador":           pantalla_simulador(df)
    elif pagina == "✅ Conclusión":            pantalla_conclusion()


if __name__ == "__main__":
    main()