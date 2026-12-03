"""Fleet Maintenance Cockpit - single-file Streamlit app.
Install: python -m pip install streamlit altair pandas reportlab arabic-reshaper python-bidi
Run:     python -m streamlit run app.py
"""
import io
import html
import re
import datetime as dt

import altair as alt
import pandas as pd
import streamlit as st

try:
    from backend import (
        LEVELS,
        ask_fleet,
        explain,
        explanation_unavailable_reason,
        format_risk_pct,
        level,
        level_color,
        level_label,
        load_predictions,
    )
    DEMO = False
except ModuleNotFoundError as exc:
    if exc.name != "backend":
        raise
    import numpy as np
    DEMO = True
    LEVELS = {
        "critical": {"color": "c", "labels": {"fr": "Critique", "en": "Critical", "ar": "حرج"}},
        "high": {"color": "h", "labels": {"fr": "Élevé", "en": "High", "ar": "مرتفع"}},
        "medium": {"color": "h", "labels": {"fr": "Moyen", "en": "Medium", "ar": "متوسط"}},
        "low": {"color": "l", "labels": {"fr": "Faible", "en": "Low", "ar": "منخفض"}},
    }

    def level(risk, rank=None, fleet_size=None):
        if rank is not None and fleet_size is not None and rank <= max(1, int(np.ceil(fleet_size * 0.01))):
            return "critical"
        return "high" if risk >= 0.5 else "medium" if risk >= 0.25 else "low"

    def level_color(risk_level):
        return LEVELS[risk_level]["color"]

    def level_label(risk_level, language):
        return LEVELS[risk_level]["labels"][language]

    def format_risk_pct(risk):
        percentage = float(risk) * 100
        if percentage >= 99.9:
            return "> 99.9%"
        return f"{percentage:.1f}%" if percentage >= 1 else f"{percentage:.3g}%"

    def explanation_unavailable_reason(vehicle_id, language):
        return None

    _S = ["Couple moteur", "Usure composant", "Température moteur", "Régime", "Écart thermique"]

    def load_predictions():
        rng = np.random.default_rng(7)
        risk = np.sort(rng.beta(0.8, 3, 40))[::-1]
        rows = []
        for i, r in enumerate(risk, 1):
            d = rng.choice(_S, 3, replace=False)
            v = sorted(rng.uniform(0.05, 0.6, 3) * (0.4 + r), reverse=True)
            rows.append({"vehicle_id": f"TRK-{i:05d}", "risk": float(r),
                         **{f"driver_{k+1}": f"{d[k]} (+{v[k]:.2f})" for k in range(3)}})
        return pd.DataFrame(rows)

    def explain(vehicle_id, language):
        return {"fr": {"severity": "Critique", "probable_cause": "Couple moteur élevé combiné à l'usure du composant.",
                       "recommended_action": "Inspecter le système de refroidissement sous 24 h.", "urgency": "24 h"},
                "en": {"severity": "Critical", "probable_cause": "High engine torque combined with component wear.",
                       "recommended_action": "Inspect the cooling system within 24 h.", "urgency": "24 h"},
                "ar": {"severity": "حرجة", "probable_cause": "ارتفاع عزم المحرك مع تآكل المكوّن",
                       "recommended_action": "فحص نظام التبريد خلال 24 ساعة", "urgency": "24 ساعة"}}[language]

    def ask_fleet(question):
        top = load_predictions().head(3)
        return "Top 3: " + ", ".join(f"{a} ({b:.0%})" for a, b in zip(top.vehicle_id, top.risk))

st.set_page_config(page_title="Fleet Cockpit", page_icon="🛰️", layout="wide")
if DEMO:
    st.error("DEMO DATA - not the real pipeline")

T = {
    "fr": {"title": "COCKPIT MAINTENANCE FLOTTE", "sub": "Prédire. Expliquer. Agir.",
           "kpi_fleet": "CAMIONS SURVEILLÉS", "kpi_crit": "RISQUE CRITIQUE", "kpi_avg": "RISQUE MOYEN",
           "fleet": "FLOTTE · TRIÉE PAR RISQUE", "pick": "Camion", "detail": "ANALYSE DU CAMION",
           "risk": "Score de risque", "vs": "vs flotte", "drivers": "FACTEURS DE RISQUE (SHAP)",
           "severity": "Gravité", "cause": "Cause probable", "action": "Action recommandée", "urgency": "Urgence",
           "dl": "⬇ Télécharger le bon de travail (PDF)", "chat": "ASSISTANT FLOTTE",
           "ph": "Quel camion inspecter en premier ?", "q1": "Quel camion inspecter en premier ?",
           "q2": "Combien d'alertes critiques ?", "empty": "Aucune donnée de flotte disponible.",
           "analyzing": "Analyse de la flotte…",
           "noexp": "Explication indisponible pour ce camion.",
           "not_precomputed": "Explication non pré-calculée pour ce camion.", "err": "Réponse indisponible, réessaie.",
           "level": "Niveau", "lv": {"c": "CRITIQUE", "h": "ÉLEVÉ", "l": "NORMAL"}, "wo": "BON DE TRAVAIL",
           "notes": "Remarques du mécanicien", "notes_ph": "Pièces à commander, observations, précautions...",
           "chk": ["Intervention effectuée", "Pièces remplacées", "Camion remis en service"],
           "s1": "Mécanicien", "s2": "Responsable flotte", "gen": "Généré le", "top": "Top 50 affichés",
           "nopdf": "PDF indisponible. Installe : python -m pip install reportlab arabic-reshaper python-bidi"},
    "en": {"title": "FLEET MAINTENANCE COCKPIT", "sub": "Predict. Explain. Act.",
           "kpi_fleet": "TRUCKS MONITORED", "kpi_crit": "CRITICAL-RISK TRUCKS", "kpi_avg": "AVERAGE RISK",
           "fleet": "FLEET · SORTED BY RISK", "pick": "Truck", "detail": "TRUCK ANALYSIS",
           "risk": "Risk score", "vs": "vs fleet", "drivers": "RISK DRIVERS (SHAP)",
           "severity": "Severity", "cause": "Probable cause", "action": "Recommended action", "urgency": "Urgency",
           "dl": "⬇ Download work order (PDF)", "chat": "FLEET ASSISTANT",
           "ph": "Which truck should I inspect first?", "q1": "Which truck should I inspect first?",
           "q2": "How many critical alerts?", "empty": "No fleet data available.",
           "analyzing": "Analyzing the fleet...",
           "noexp": "No explanation available for this truck.",
           "not_precomputed": "Explanation not precomputed for this truck.", "err": "Answer unavailable, please retry.",
           "level": "Level", "lv": {"c": "CRITICAL", "h": "HIGH", "l": "NORMAL"}, "wo": "WORK ORDER",
           "notes": "Mechanic's remarks", "notes_ph": "Parts to order, observations, precautions...",
           "chk": ["Work completed", "Parts replaced", "Truck back in service"],
           "s1": "Mechanic", "s2": "Fleet manager", "gen": "Generated on", "top": "Top 50 shown",
           "nopdf": "PDF unavailable. Install: python -m pip install reportlab arabic-reshaper python-bidi"},
    "ar": {    "title": "لوحة صيانة الأسطول", "sub": "توقّع. فسّر. تصرّف.",
    "kpi_fleet": "الشاحنات المراقبة", "kpi_crit": "شاحنات ذات مخاطر حرجة", "kpi_avg": "متوسط الخطر",
           "fleet": "الأسطول · مرتّب حسب الخطر", "pick": "الشاحنة", "detail": "تحليل الشاحنة",
           "risk": "درجة المخاطر", "vs": "مقارنة بالأسطول", "drivers": "عوامل الخطر · SHAP",
           "severity": "الخطورة", "cause": "السبب المحتمل", "action": "الإجراء الموصى به", "urgency": "الاستعجال",
           "dl": "⬇ تنزيل أمر العمل (PDF)", "chat": "مساعد الأسطول",
           "ph": "أي شاحنة يجب فحصها أولاً؟", "q1": "أي شاحنة يجب فحصها أولاً؟",
           "q2": "كم عدد التنبيهات الحرجة؟", "empty": "لا توجد بيانات للأسطول.",
           "analyzing": "جارٍ تحليل الأسطول...",
           "noexp": "لا يوجد شرح لهذه الشاحنة.",
           "not_precomputed": "لم يتم إعداد شرح مسبق لهذه الشاحنة.", "err": "الجواب غير متاح، حاول مجدداً.",
           "level": "المستوى", "lv": {"c": "حرج", "h": "مرتفع", "l": "عادي"}, "wo": "أمر عمل",
           "notes": "ملاحظات الميكانيكي", "notes_ph": "قطع الغيار، ملاحظات، احتياطات...",
           "chk": ["تم تنفيذ العمل", "تم استبدال القطع", "عادت الشاحنة للخدمة"],
           "s1": "الميكانيكي", "s2": "مسؤول الأسطول", "gen": "تاريخ الإنشاء", "top": "أعلى 50 معروضة",
           "nopdf": "ملف PDF غير متاح. ثبّت: python -m pip install reportlab arabic-reshaper python-bidi"},
}
PDF_COL = {"c": "#e0143c", "h": "#d98c00", "l": "#0a9f6e"}


def clean(value):
    if value is None or pd.isna(value):
        return "—"
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return "—"
    return re.sub(r"\b(?:none|nan)\b", "—", text, flags=re.IGNORECASE)


# ---------- header controls ----------
hl, hm, hr = st.columns([4, 1.3, 1.5])
with hm:
    theme_pick = st.radio("theme", ["Auto", "🌙", "☀️"], horizontal=True, label_visibility="collapsed", key="theme_c")
with hr:
    lang = st.radio("lang", ["FR", "EN", "AR"], horizontal=True, label_visibility="collapsed", key="lang_c").lower()
t = T[lang]
ar = lang == "ar"

if theme_pick == "Auto":  # follow the device / browser setting
    try:
        mode = st.context.theme.type or "dark"
    except Exception:
        mode = "dark"
else:
    mode = "dark" if theme_pick == "🌙" else "light"

P = ({"bg": "#05070f", "tx": "#d9e8ff", "mut": "#7fa6c9", "c1": "rgba(18,28,52,.78)", "c2": "rgba(10,16,34,.78)",
      "line": "rgba(0,229,255,.24)", "a": "#00e5ff", "b": "#ff2bd6", "in": "#070b17", "st": "#ffffff",
      "grid": "rgba(0,229,255,.05)", "g1": "rgba(0,229,255,.14)", "g2": "rgba(255,43,214,.12)",
      "c": "#ff3b5c", "h": "#ffb800", "l": "#2bffa8"} if mode == "dark" else
     {"bg": "#eef4fb", "tx": "#14233b", "mut": "#5b6f8a", "c1": "rgba(255,255,255,.92)", "c2": "rgba(244,249,255,.92)",
      "line": "rgba(0,120,160,.28)", "a": "#0086b8", "b": "#c11fa8", "in": "#ffffff", "st": "#0b1a30",
      "grid": "rgba(0,120,160,.07)", "g1": "rgba(0,160,210,.16)", "g2": "rgba(200,40,180,.10)",
      "c": "#e0143c", "h": "#d98c00", "l": "#0a9f6e"})
COL = {k: P[k] for k in "chl"}
RTL = f"""
.block-container,[data-testid="stMarkdownContainer"],[data-testid="stChatMessage"],label,textarea,input
{{direction:rtl;text-align:right}}
[data-testid="stRadio"]>div{{flex-direction:row-reverse}}
""" if ar else ""

with hl:
    st.markdown(f'<div class="hero">{t["title"]}</div>'
                f'<div class="sub">{t["sub"]}{" · DEMO" if DEMO else ""}</div>', unsafe_allow_html=True)

# <span class="dot"></span>

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&family=Noto+Kufi+Arabic:wght@400;600;700&display=swap');
:root{{--bg:{P['bg']};--tx:{P['tx']};--mut:{P['mut']};--c1:{P['c1']};--c2:{P['c2']};--line:{P['line']};
--a:{P['a']};--b:{P['b']};--in:{P['in']};--st:{P['st']}}}
#MainMenu,footer,header{{visibility:hidden}}
.stApp{{background:radial-gradient(1100px 600px at 8% -10%,{P['g1']},transparent 60%),
radial-gradient(900px 520px at 100% 0%,{P['g2']},transparent 55%),var(--bg);
font-family:'Rajdhani','Noto Kufi Arabic',sans-serif;color:var(--tx)}}
.stApp::before{{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
background-image:linear-gradient({P['grid']} 1px,transparent 1px),linear-gradient(90deg,{P['grid']} 1px,transparent 1px);
background-size:46px 46px;mask-image:radial-gradient(ellipse at center,#000 30%,transparent 80%)}}
.block-container{{padding-top:1.4rem;max-width:1250px;position:relative;z-index:1}}
.stApp p,.stApp label,.stApp li,[data-testid="stMetricLabel"] *{{color:var(--tx)}}
.hero{{font-family:'Orbitron','Noto Kufi Arabic',sans-serif;font-weight:900;font-size:2rem;letter-spacing:.07em;
background:linear-gradient(90deg,var(--a),var(--b));-webkit-background-clip:text;color:transparent}}
.hero .dot{{-webkit-text-fill-color:initial}}
.sub{{color:var(--mut);letter-spacing:.3em;text-transform:uppercase;font-size:.85rem}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;background:{P['l']};box-shadow:0 0 12px {P['l']};
margin-inline-end:8px;animation:p 1.6s infinite}}@keyframes p{{50%{{opacity:.3}}}}
.sec{{font-family:'Orbitron','Noto Kufi Arabic',sans-serif;font-size:.8rem;letter-spacing:.22em;color:var(--a);
margin:1.6rem 0 .7rem;padding-bottom:.4rem;border-bottom:1px solid var(--line)}}
.glass{{background:linear-gradient(160deg,var(--c1),var(--c2));border:1px solid var(--line);border-radius:14px;
padding:16px 18px;box-shadow:0 0 24px {P['g1']};backdrop-filter:blur(8px);margin-bottom:12px;color:var(--tx)}}
.kpi{{text-align:center}}.kpi b{{display:block;font-family:'Orbitron',sans-serif;font-size:2rem;color:var(--st);text-shadow:0 0 18px var(--c)}}
.kpi span{{font-size:.75rem;letter-spacing:.2em;color:var(--mut)}}
.lbl{{font-size:.72rem;letter-spacing:.2em;color:var(--mut);text-transform:uppercase}}
.val{{font-size:1.15rem;font-weight:600;color:var(--st);margin-top:4px}}
.badge{{display:inline-block;padding:2px 14px;border-radius:99px;font-weight:700;letter-spacing:.1em;border:1px solid var(--c);
color:var(--c);background:color-mix(in srgb,var(--c) 14%,transparent);box-shadow:0 0 12px color-mix(in srgb,var(--c) 35%,transparent)}}
.ring{{width:170px;height:170px;border-radius:50%;margin:auto;display:grid;place-items:center;
background:conic-gradient(var(--c) calc(var(--p)*1%),{P['grid']} 0);box-shadow:0 0 30px color-mix(in srgb,var(--c) 45%,transparent)}}
.ring div{{width:136px;height:136px;border-radius:50%;background:var(--in);display:grid;place-items:center;
font-family:'Orbitron',sans-serif;font-size:2rem;font-weight:700;color:var(--st)}}
.tbl{{max-height:320px;overflow-y:auto;border:1px solid var(--line);border-radius:14px;background:var(--c1)}}
.tbl table{{width:100%;border-collapse:collapse;font-size:.95rem}}
.tbl th{{position:sticky;top:0;background:var(--in);color:var(--a);font-size:.7rem;letter-spacing:.18em;padding:10px 12px;text-align:start}}
.tbl td{{padding:8px 12px;border-top:1px solid {P['grid']};color:var(--tx)}}.tbl tr:hover td{{background:{P['g1']}}}
.bar{{height:8px;border-radius:6px;background:{P['grid']};min-width:90px}}.bar i{{display:block;height:100%;border-radius:6px}}
[data-testid="stMetric"]{{text-align:center}}[data-testid="stMetricValue"],[data-testid="stMetricValue"] *{{font-family:'Orbitron',sans-serif;color:var(--st)}}
.stDownloadButton button,.stButton button{{background:linear-gradient(90deg,{P['g1']},{P['g2']});border:1px solid var(--a);
color:var(--st);border-radius:10px;font-weight:700}}
.stDownloadButton button:hover,.stButton button:hover{{box-shadow:0 0 20px {P['g1']};border-color:var(--b);color:var(--st)}}
.stDownloadButton button *,.stButton button *{{color:var(--st)}}
[data-baseweb="select"]>div{{background:var(--in)!important;border-color:var(--line)!important}}
[data-baseweb="select"] *{{color:var(--tx)!important}}
[data-baseweb="popover"] ul{{background:var(--in)!important}}[data-baseweb="popover"] li{{color:var(--tx)!important}}
[data-testid="stTextArea"] textarea{{background:var(--in)!important;color:var(--tx)!important;border:1px solid var(--line)!important}}
[data-testid="stBottom"]>div,[data-testid="stBottomBlockContainer"]{{background:transparent!important}}
[data-testid="stChatInput"]{{background:var(--in)!important;border:1px solid var(--line);border-radius:12px}}
[data-testid="stChatInput"] textarea{{color:var(--tx)!important;background:transparent!important}}
[data-testid="stChatMessage"]{{background:var(--c1);border:1px solid var(--line);border-radius:12px}}
{RTL}
</style>""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_data(show_spinner=False, ttl=600)
def get_fleet():
    return load_predictions()


@st.cache_data(show_spinner="Loading the maintenance explanation...", ttl=3600)
def cached_explain(vid, language):
    return explain(vid, language)


try:
    df = get_fleet()
except Exception:
    df = None
if df is None or len(df) == 0 or not {"vehicle_id", "risk"}.issubset(df.columns):
    st.markdown(f'<div class="glass">🛰️ {t["empty"]}</div>', unsafe_allow_html=True)
    st.stop()

df = df.copy()
for c in ("driver_1", "driver_2", "driver_3"):
    if c not in df:
        df[c] = ""
df["risk"] = pd.to_numeric(df["risk"], errors="coerce").fillna(0)
if df["risk"].max() > 1.5:
    df["risk"] = df["risk"] / 100
df = df.sort_values("risk", ascending=False).reset_index(drop=True)
risk_ranks = df["risk"].rank(method="first", ascending=False)
df["lv"] = [
    level(risk, rank, len(df))
    for risk, rank in zip(df["risk"], risk_ranks)
]
level_counts = df["lv"].value_counts().reindex(LEVELS, fill_value=0)
n_crit, n_high, avg = int(level_counts["critical"]), int(level_counts["high"]), float(df["risk"].mean())

# ---------- KPIs ----------
for col, num, lab, c in zip(st.columns(3), (len(df), n_crit, format_risk_pct(avg)), (t["kpi_fleet"], t["kpi_crit"], t["kpi_avg"]),
                            (P["a"], P["c"], P["b"])):
    col.markdown(f'<div class="glass kpi" style="--c:{c}"><b>{clean(num)}</b><span>{clean(lab)}</span></div>', unsafe_allow_html=True)
st.caption(" · ".join(
    f"{level_label(name, lang)}: {int(level_counts[name])}"
    for name in ("critical", "high", "medium", "low")
))

# ---------- fleet table (HTML: full control over colors and RTL) ----------
st.markdown(f'<div class="sec">{t["fleet"]}</div>', unsafe_allow_html=True)
rows = ""
for r in df.head(50).itertuples():
    c = COL[level_color(r.lv)]
    drv = " · ".join(
        text for text in (clean(r.driver_1), clean(r.driver_2), clean(r.driver_3))
        if text != "—"
    )
    drv = html.escape(drv)
    vehicle_id = html.escape(clean(r.vehicle_id))
    rows += (f'<tr><td><b>{vehicle_id}</b></td><td><div class="bar"><i style="width:{r.risk*100:.0f}%;background:{c}"></i></div></td>'
             f'<td>{format_risk_pct(r.risk)}</td><td><span class="badge" style="--c:{c}">{level_label(r.lv, lang)}</span></td><td>{drv}</td></tr>')
st.markdown(f'<div class="tbl" dir="{"rtl" if ar else "ltr"}"><table><tr><th>ID</th><th>{t["risk"]}</th><th>%</th>'
            f'<th>{t["level"]}</th><th>SHAP</th></tr>{rows}</table></div>', unsafe_allow_html=True)
if len(df) > 50:
    st.caption(t["top"])

# ---------- detail ----------
st.markdown(f'<div class="sec">{t["detail"]}</div>', unsafe_allow_html=True)
vid = st.selectbox(t["pick"], df.vehicle_id.tolist(), index=0)
row = df[df.vehicle_id == vid].iloc[0]
lv = row["lv"]
lv_color = level_color(lv)
c1, c2, c3 = st.columns([1, 1.3, 1.5])

with c1:
    st.markdown(f'<div class="glass"><div class="ring" style="--c:{COL[lv_color]};--p:{row.risk*100:.0f}"><div>{format_risk_pct(row.risk)}</div></div></div>',
                unsafe_allow_html=True)
    st.metric(t["risk"], format_risk_pct(row.risk), delta=f"{(row.risk-avg)*100:+.0f} pts {t['vs']}", delta_color="inverse")

with c2:
    st.markdown(f'<div class="lbl">{t["drivers"]}</div>', unsafe_allow_html=True)
    items = []
    for i, k in enumerate(("driver_1", "driver_2", "driver_3")):
        s = clean(row[k])
        if s != "—":
            m = re.findall(r"[-+]?\d*\.?\d+", s)
            items.append((re.sub(r"\s*\(?[-+]?\d*\.?\d+\)?\s*$", "", s) or s, abs(float(m[-1])) if m else 3 - i))
    if items:
        ch = pd.DataFrame(items, columns=["f", "v"])
        chart = (alt.Chart(ch).mark_bar(cornerRadiusEnd=5, size=22)
                 .encode(x=alt.X("v:Q", title=None, axis=alt.Axis(labels=False, grid=False, ticks=False, domain=False),
                                 scale=alt.Scale(reverse=ar)),
                         y=alt.Y("f:N", sort="-x", title=None, axis=alt.Axis(labelColor=P["tx"], labelFontSize=13, labelLimit=170,
                                                                             domain=False, ticks=False, orient="right" if ar else "left")),
                         color=alt.Color("v:Q", scale=alt.Scale(range=[P["a"], P["b"]]), legend=None),
                         tooltip=["f", alt.Tooltip("v:Q", format=".2f")])
                 .properties(height=170).configure(background="transparent").configure_view(stroke=None))
        st.altair_chart(chart, width="stretch")

with c3:
    try:
        ex = cached_explain(vid, lang)
    except Exception:
        ex = None
    if not ex:
        missing_reason = explanation_unavailable_reason(vid, lang)
        message = t["not_precomputed"] if missing_reason == "not_precomputed" else t["noexp"]
        st.markdown(f'<div class="glass">{message}</div>', unsafe_allow_html=True)
        ex = {}
    sev_text = clean(ex.get("severity"))
    urg_text = clean(ex.get("urgency"))
    cause_text = clean(ex.get("probable_cause"))
    act_text = clean(ex.get("recommended_action"))
    sev = html.escape(sev_text)
    urg = html.escape(urg_text)
    cause = html.escape(cause_text)
    act = html.escape(act_text)
    st.markdown(f"""<div class="glass" style="--c:{COL[lv_color]}">
      <span class="lbl">{t['severity']}</span> <span class="badge">{sev}</span>
      &nbsp; <span class="lbl">{t['urgency']}</span> <span class="badge" style="--c:{P['a']}">{urg}</span>
      <div class="lbl" style="margin-top:14px">{t['cause']}</div><div class="val">{cause}</div>
      <div class="lbl" style="margin-top:14px">{t['action']}</div><div class="val">{act}</div></div>""", unsafe_allow_html=True)
    notes = clean(st.text_area(t["notes"], key=f"notes_{vid}", height=90, placeholder=t["notes_ph"]))


# ---------- styled PDF work order ----------
def _fonts():
    import os
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    R = ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]
    B = ["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"]
    r = next((p for p in R if os.path.exists(p)), None)
    b = next((p for p in B if os.path.exists(p)), None)
    if not r:
        return "Helvetica", "Helvetica-Bold"
    pdfmetrics.registerFont(TTFont("WF", r))
    pdfmetrics.registerFont(TTFont("WFB", b or r))
    return "WF", "WFB"


def make_pdf():
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import simpleSplit
    from reportlab.lib.colors import HexColor, white
    f, fb = _fonts()
    W, H = A4
    M = 42
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    _ = c.setTitle(f"{t['wo']} {vid}")

    def sh(s):
        s = str(s)
        if not ar:
            return s
        try:
            from arabic_reshaper import reshape
            from bidi.algorithm import get_display
            return get_display(reshape(s))
        except Exception:
            return s

    def put(s, y, size=11, font=None, col="#14233b", x0=M, x1=W - M):
        _ = c.setFont(font or f, size)
        _ = c.setFillColor(HexColor(col))
        _ = c.drawRightString(x1, y, sh(s)) if ar else c.drawString(x0, y, str(s))

    def put_ltr(s, x, y, size=11, font=None, col="#14233b"):
        _ = c.setFont(font or f, size)
        _ = c.setFillColor(HexColor(col))
        _ = c.drawString(x, y, str(s))

    def para(s, y, size=11, font=None, col="#14233b", x0=M, x1=W - M):
        for ln in simpleSplit(str(s), font or f, size, x1 - x0):
            _ = put(ln, y, size, font, col, x0, x1)
            y -= size + 4
        return y

    def sec(title, y):
        if ar and title == t["drivers"]:
            _ = put("عوامل الخطر", y, 9, fb, "#0086b8")
            _ = put_ltr("SHAP", M, y, 9, fb, "#0086b8")
        else:
            _ = put(title.upper() if not ar else title, y, 9, fb, "#0086b8")
        _ = c.setStrokeColor(HexColor("#cfe3ef"))
        _ = c.line(M, y - 6, W - M, y - 6)
        return y - 24

    # header band
    _ = c.setFillColor(HexColor("#070b17"))
    _ = c.rect(0, H - 120, W, 120, stroke=0, fill=1)
    _ = c.setFillColor(HexColor("#00e5ff"))
    _ = c.rect(0, H - 123, W, 3, stroke=0, fill=1)
    _ = put(t["wo"], H - 50, 12, fb, "#00e5ff")
    timestamp = dt.datetime.now().strftime("%Y-%m-%d  %H:%M")
    if ar:
        _ = put_ltr(vid, M, H - 86, 28, fb, "#ffffff")
        _ = put_ltr(timestamp, M, H - 106, 9, f, "#7fa6c9")
    else:
        _ = put(vid, H - 86, 28, fb, "#ffffff")
        _ = put(timestamp, H - 106, 9, f, "#7fa6c9")
    px = M if ar else W - M - 130
    _ = c.setFillColor(HexColor(PDF_COL[lv_color]))
    _ = c.roundRect(px, H - 102, 130, 50, 12, stroke=0, fill=1)
    _ = c.setFillColor(white)
    _ = c.setFont(fb, 8)
    _ = c.drawCentredString(px + 65, H - 68, sh(level_label(lv, lang)))
    _ = c.setFont(fb, 22)
    _ = c.drawCentredString(px + 65, H - 92, format_risk_pct(row.risk))

    y = H - 160
    y = sec(t["severity"] + " / " + t["urgency"], y)
    y = para(f"{sev_text}   |   {urg_text}", y, 15, fb, PDF_COL[lv_color]) - 8
    y = sec(t["cause"], y)
    y = para(cause_text, y, 12) - 8
    y = sec(t["action"], y)
    y = para(act_text, y, 12, fb) - 8
    y = sec(t["drivers"], y)
    for it in items:
        y = para(f"•  {it[0]}", y, 11)
    y -= 8
    y = sec(t["notes"], y)
    bh = 96
    _ = c.setStrokeColor(HexColor("#cfe3ef"))
    _ = c.roundRect(M, y - bh + 14, W - 2 * M, bh, 8, stroke=1, fill=0)
    if notes != "—" and notes.strip():
        _ = para(notes.strip()[:500], y - 4, 10, f, "#14233b", M + 10, W - M - 10)
    else:
        for k in range(4):
            _ = c.line(M + 10, y - 14 - k * 20, W - M - 10, y - 14 - k * 20)
    y -= bh + 14
    for item in t["chk"]:
        _ = c.setStrokeColor(HexColor("#14233b"))
        if ar:
            _ = c.rect(W - M - 10, y - 1, 10, 10)
            _ = put(item, y, 10.5, f, "#14233b", M, W - M - 18)
        else:
            _ = c.rect(M, y - 1, 10, 10)
            _ = put(item, y, 10.5, f, "#14233b", M + 18, W - M)
        y -= 20
    # signatures + footer
    for lab, a, b in ((t["s1"], M, M + 200), (t["s2"], W - M - 200, W - M)):
        _ = c.setStrokeColor(HexColor("#14233b"))
        _ = c.line(a, 105, b, 105)
        _ = put(lab, 92, 9, f, "#5b6f8a", a, b)
    _ = c.setFillColor(HexColor("#00e5ff"))
    _ = c.rect(0, 0, W, 6, stroke=0, fill=1)
    footer_timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    if ar:
        _ = put(t["gen"], 40, 8, f, "#5b6f8a")
        _ = put_ltr(f"{footer_timestamp} · {vid}", M, 40, 8, f, "#5b6f8a")
    else:
        _ = put(f"{t['gen']} {footer_timestamp}  ·  {vid}", 40, 8, f, "#5b6f8a")
    _ = c.save()
    return buf.getvalue()


with c3:
    pdf = None
    if ex:
        try:
            pdf = make_pdf()
        except Exception:
            st.warning(t["nopdf"])
    st.download_button(
        t["dl"],
        pdf or b"",
        file_name=f"work_order_{vid}.pdf",
        mime="application/pdf",
        width="stretch",
        disabled=not bool(ex) or pdf is None,
    )

# ---------- chat ----------
st.markdown(f'<div class="sec">{t["chat"]}</div>', unsafe_allow_html=True)
st.session_state.setdefault("chat", [])
st.session_state.setdefault("chat_busy", False)
q1, q2, _ = st.columns([1, 1, 2])
pending = t["q1"] if q1.button(t["q1"], width="stretch") else t["q2"] if q2.button(t["q2"], width="stretch") else None
with st.container():
    question = st.chat_input(t["ph"]) or pending
if question and not st.session_state.chat_busy:
    st.session_state.chat_busy = True
    st.session_state.chat.append({"role": "user", "content": question})
    try:
        with st.spinner(t["analyzing"]):
            answer = ask_fleet(question)
        ans = clean(answer)
        if ans == "—":
            ans = t["err"]
    except Exception:
        ans = t["err"]
    finally:
        st.session_state.chat_busy = False
    st.session_state.chat.append({"role": "assistant", "content": ans})
for message in st.session_state.chat:
    role, msg = message["role"], clean(message["content"])
    with st.chat_message(role):
        if role == "assistant" and msg == t["err"]:
            st.error(msg)
        else:
            st.write(msg)