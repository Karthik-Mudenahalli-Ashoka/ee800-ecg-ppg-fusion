"""
Live demo: ECG + PPG fusion for atrial fibrillation (AF) detection under noise.

Run it from the same folder as the phase files, after train_final.py has finished:

    pip install streamlit
    streamlit run demo_app.py

Research demo only. It is not a medical device.
"""
import os, sys
import numpy as np
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase2b_rhythm_features import feats
from phase4_noise_robustness import corrupt_ecg, corrupt_ppg
from phase5_final_evaluation import cfeats, Gated3   # Gated3 is needed to load the saved model

ASSETS = os.environ.get("DEMO_ASSETS", "demo_assets")
FS = 125
SNR_CHOICES = ["off", "24", "18", "12", "6", "0", "-6"]
ECG_NOISE = {"Electrode motion": "em", "Muscle": "ma", "Baseline wander": "bw"}

st.set_page_config(page_title="ECG + PPG fusion demo", layout="wide")


@st.cache_resource
def load_everything():
    models = joblib.load(os.path.join(ASSETS, "final_models.joblib"))
    data = np.load(os.path.join(ASSETS, "demo_assets.npz"))
    return models, {k: data[k] for k in data.files}


try:
    models, data = load_everything()
except Exception as err:
    st.error(f"Could not load the demo files from '{ASSETS}'. Run train_final.py first. ({err})")
    st.stop()

thr = models["thr"]

st.title("Noise robust AF detection with ECG + PPG")
st.caption("Research demo for the EE800 project. Not a medical device. The windows shown are from patients "
           "the models never saw during training.")

# ---------------------------------------------------------------- sidebar controls
with st.sidebar:
    st.header("Pick a window")
    kind = st.radio("Heart rhythm of the window", ["AF", "Not AF"], horizontal=True)
    ids = np.where(data["y"] == (1 if kind == "AF" else 0))[0]
    n = st.slider("Example number", 1, len(ids), 1)
    i = ids[n - 1]

    st.header("Add noise")
    ecg_snr = st.select_slider("ECG noise level (SNR in dB, lower is noisier)", SNR_CHOICES, value="off")
    ecg_type = st.selectbox("ECG noise type (used once the level above is not off)", list(ECG_NOISE),
                            disabled=(ecg_snr == "off"))
    ppg_snr = st.select_slider("Wrist motion on the PPG (SNR in dB, lower is noisier)", SNR_CHOICES, value="off")
    seed = st.number_input("Noise seed", 0, 999, 1)

# ---------------------------------------------------------------- build the window the user sees
ecg0, ppg0 = data["ecg"][i], data["ppg"][i]
ecg, ppg = ecg0, ppg0
if ecg_snr != "off":
    ecg = corrupt_ecg(ecg0[None], data[ECG_NOISE[ecg_type]], int(ecg_snr), int(seed))[0]
if ppg_snr != "off":
    ppg = corrupt_ppg(ppg0[None], data["acc"], int(ppg_snr), int(seed) + 7)[0]

# ---------------------------------------------------------------- run the models
Fe, Fp, C = feats(ecg[None], "ecg"), feats(ppg[None], "ppg"), cfeats(ecg[None], ppg[None])
p_ecg = float(models["ecg"].predict_proba(Fe)[0, 1])
p_ppg = float(models["ppg"].predict_proba(Fp)[0, 1])
p_fus = float(models["fusion"].predict_proba(np.hstack([Fe, Fp]))[0, 1])
gate = models["gate"].predict(Fe, Fp, C)[1][0]
g_ecg, g_ppg = float(gate[0]), float(gate[1])
truth_is_af = bool(data["y"][i] == 1)

# ---------------------------------------------------------------- waveforms
t = np.arange(len(ecg)) / FS
c1, c2 = st.columns(2)
for col, sig, orig, title, color in [(c1, ecg, ecg0, "ECG (chest sticker)", "#0072B2"),
                                     (c2, ppg, ppg0, "PPG (smartwatch)", "#D55E00")]:
    fig, ax = plt.subplots(figsize=(6, 2.2))
    if sig is not orig:
        ax.plot(t, orig, color="#bbbbbb", lw=0.8, label="clean")
    ax.plot(t, sig, color=color, lw=0.9, label="shown to the model")
    ax.set_title(title, fontsize=10); ax.set_xlabel("seconds"); ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    if sig is not orig:
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(); col.pyplot(fig); plt.close(fig)

st.markdown(f"**True rhythm of this window: {'AF (irregular heartbeat)' if truth_is_af else 'Not AF'}**")

# ---------------------------------------------------------------- model outputs
st.subheader("What each model says")
m1, m2, m3 = st.columns(3)
for col, name, p in [(m1, "ECG only", p_ecg), (m2, "PPG only", p_ppg), (m3, "Fusion (ECG + PPG)", p_fus)]:
    says_af = p >= thr
    ok = "correct" if says_af == truth_is_af else "WRONG"
    col.metric(name, f"{p * 100:.0f}% AF")
    col.markdown(f"Says **{'AF' if says_af else 'not AF'}**, which is **{ok}**")

st.subheader("Which sensor does the fusion model trust?")
fig, ax = plt.subplots(figsize=(6, 1.6))
ax.barh(["PPG", "ECG"], [g_ppg, g_ecg], color=["#D55E00", "#0072B2"])
ax.set_xlim(0, 1); ax.set_xlabel("trust weight from the gate")
for y_, v in zip([0, 1], [g_ppg, g_ecg]):
    ax.text(min(v + 0.02, 0.9), y_, f"{v:.2f}", va="center", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); st.pyplot(fig); plt.close(fig)

if ecg_snr != "off" and ppg_snr != "off" and int(ecg_snr) <= 0 and int(ppg_snr) <= 0:
    st.warning("Both signals are very noisy. This is the known limit of the model: when both sensors are bad it "
               "tends to raise false alarms, and it cannot tell that it is wrong.")

with st.expander("How to read this"):
    st.write(
        "Each model turns a 10 second window into a probability of AF. The fusion model uses both sensors. "
        "Its gate gives each sensor a trust weight that adds up to 1. Try adding wrist motion to the PPG: "
        "on average the PPG only model gets worse, while the fusion model leans on the ECG and stays much more accurate. "
        "A single window can behave differently, so try several examples and several noise seeds. "
        f"The AF decision line for the fusion model is {thr * 100:.0f}% (chosen on clean held out windows). "
        "Single windows are only examples. The results in the report come from all patients with cross validation.")
