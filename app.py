from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title="Alloy strength estimator", page_icon="🔩", layout="centered")

MODEL_PATH = Path(__file__).parent / "alloy_strength_best_model.joblib"
FEATURES = ["temperature_C", "duration_h", "composition_pct"]
RANGES = {  # training ranges (rounded to the course limits)
    "temperature_C": (150.0, 350.0),
    "duration_h": (1.0, 8.0),
    "composition_pct": (1.0, 5.0),
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;800&family=Source+Serif+4:wght@400;600&display=swap');
:root{--ink:#1c2430;--steel:#e8ebee;--panel:#f7f8f9;--line:#c9d0d6;--heat:#d9480f;}
.stApp{background:var(--steel);}
html,body,[class*="css"]{font-family:'Archivo',system-ui,sans-serif;color:var(--ink);}
.block-container{max-width:760px;padding-top:2.2rem;}
.hero h1{font-weight:800;font-size:2.3rem;line-height:1.1;margin:0 0 .4rem;letter-spacing:-.02em;}
.hero p{font-family:'Source Serif 4',serif;font-size:1.05rem;color:#4a5562;margin:0 0 .8rem;}
.heatbar{height:8px;border-radius:4px;background:linear-gradient(90deg,#3b6ea5 0%,#d9a441 45%,#d9480f 100%);margin-bottom:1.4rem;}
[data-testid="stForm"]{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:1.2rem 1.4rem;}
div.stButton>button,div[data-testid="stFormSubmitButton"]>button{background:var(--ink);color:#fff;border:0;border-radius:4px;
  font-weight:600;padding:.7rem 1rem;width:100%;font-size:1.05rem;}
div.stButton>button:hover,div[data-testid="stFormSubmitButton"]>button:hover{background:var(--heat);color:#fff;}
div.stButton>button:focus-visible,div[data-testid="stFormSubmitButton"]>button:focus-visible{outline:3px solid var(--heat);outline-offset:2px;}
.result{background:var(--ink);color:#fff;border-radius:6px;padding:1.4rem 1.6rem;margin:1.2rem 0;border-left:8px solid var(--heat);}
.result .label{font-size:.95rem;opacity:.8;}
.result .value{font-size:3rem;font-weight:800;line-height:1.1;}
.result .unit{font-size:1.2rem;font-weight:400;opacity:.8;margin-left:.3rem;}
.result .sub{font-size:.9rem;opacity:.75;margin-top:.3rem;}
.note{font-size:.85rem;color:#4a5562;border-top:1px solid var(--line);padding-top:.8rem;margin-top:1.5rem;}
@media (max-width:600px){.hero h1{font-size:1.7rem}.result .value{font-size:2.3rem}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero"><h1>Alloy tensile strength estimator</h1>
<p>Enter the heat-treatment conditions to estimate tensile strength (Rm) in MPa.</p></div>
<div class="heatbar"></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file not found: {MODEL_PATH.name}. Place it in the same folder as app.py.")
    st.stop()
except Exception as e:
    st.error(f"The model could not be loaded. Check that scikit-learn matches requirements.txt. Details: {e}")
    st.stop()


def predict(T, t, C):
    X = pd.DataFrame([[T, t, C]], columns=FEATURES)
    y = float(model.predict(X)[0])
    if not np.isfinite(y):
        raise ValueError("Model returned a non-finite value.")
    return y


with st.form("inputs"):
    c1, c2, c3 = st.columns(3)
    T = c1.number_input("Temperature (°C)", 0.0, 800.0, 240.0, 5.0, help="Valid range: 150 to 350 °C")
    t = c2.number_input("Holding time (h)", 0.0, 24.0, 4.0, 0.25, help="Valid range: 1 to 8 h")
    C = c3.number_input("Solute concentration (%)", 0.0, 20.0, 3.0, 0.1, help="Valid range: 1 to 5 %")
    go = st.form_submit_button("Predict strength")

if go:
    vals = {"temperature_C": T, "duration_h": t, "composition_pct": C}
    out = [f"{k} = {v:g} (valid: {lo:g} to {hi:g})" for (k, v), (lo, hi)
           in zip(vals.items(), RANGES.values()) if not lo <= v <= hi]
    if out:
        st.warning("Outside the training data, so no prediction is shown. A polynomial model gives "
                   "meaningless values beyond the range it was fitted on.\n\n" + "\n".join(f"- {o}" for o in out))
        st.session_state.pop("last", None)
    else:
        try:
            st.session_state["last"] = {**vals, "predicted_strength_MPa": round(predict(T, t, C), 2)}
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.session_state.pop("last", None)

last = st.session_state.get("last")
if last:
    st.markdown(f"""<div class="result"><div class="label">Estimated tensile strength</div>
    <div class="value">{last['predicted_strength_MPa']:.1f}<span class="unit">MPa</span></div>
    <div class="sub">at {last['temperature_C']:g} °C, {last['duration_h']:g} h, {last['composition_pct']:g} % solute</div></div>""",
                unsafe_allow_html=True)

    temps = np.linspace(*RANGES["temperature_C"], 81)
    Xc = pd.DataFrame({"temperature_C": temps, "duration_h": last["duration_h"],
                       "composition_pct": last["composition_pct"]})[FEATURES]
    curve = pd.DataFrame({"Temperature (°C)": temps, "Strength (MPa)": model.predict(Xc)})
    pt = pd.DataFrame({"Temperature (°C)": [last["temperature_C"]], "Strength (MPa)": [last["predicted_strength_MPa"]]})
    line = alt.Chart(curve).mark_line(color="#1c2430", strokeWidth=2.5).encode(
        x=alt.X("Temperature (°C):Q", scale=alt.Scale(zero=False)),
        y=alt.Y("Strength (MPa):Q", scale=alt.Scale(zero=False)))
    dot = alt.Chart(pt).mark_point(color="#d9480f", filled=True, size=140).encode(x="Temperature (°C):Q", y="Strength (MPa):Q")
    st.markdown(f"**Strength versus temperature** for {last['duration_h']:g} h and {last['composition_pct']:g} % solute")
    st.altair_chart((line + dot).properties(height=280), use_container_width=True)

    st.download_button("Download prediction (CSV)", pd.DataFrame([last]).to_csv(index=False),
                       file_name="alloy_prediction.csv", mime="text/csv")

st.markdown('<div class="note">Educational model trained on synthetic data. It is not a validated material law '
            'and is valid only for 150–350 °C, 1–8 h and 1–5 % solute.</div>', unsafe_allow_html=True)
