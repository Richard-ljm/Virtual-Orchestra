"""Streamlit listening study. All audio and model inference stay local."""
from io import BytesIO
import csv
import json
import numpy as np
import soundfile as sf
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from orchestra.data import ROOT, RATE, digest
from orchestra.dsp import HOP, check_pair
from orchestra.neural import load_net, predict

st.set_page_config(page_title="Clarinet lab · Virtual Orchestra", layout="wide")
RESULTS = ROOT / "results"
NAVY, GREEN, CORAL = "#16344b", "#00756b", "#b34728"
TITLES = {
    "t1320": "Tchaikovsky  ·  22:00   /   Clear improvement",
    "t0960": "Tchaikovsky  ·  16:00   /   Uniform gain failure",
    "t0810": "Tchaikovsky  ·  13:30   /   Damage during rests",
    "brahms-sparse": "Brahms  ·  167–173   /   Sparse texture",
    "brahms-doubling": "Brahms  ·  413–416   /   Shared pitch",
    "brahms-rest-exit": "Brahms  ·  463–505   /   Release",
    "brahms-rest-return": "Brahms  ·  463–505   /   Re-entry",
}
METHODS = {"M3": "M3  ·  Neural", "M2": "M2  ·  Six bands", "M1": "M1  ·  Uniform",
           "full": "Full subtraction", "gated": "M2 + score gate", "M0": "Original"}
SPLITS = {"check": "Additional Mozart passages", "test": "Original Mozart benchmark",
          "validation": "Tchaikovsky validation"}


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def player(folder, key, label):
    st.markdown(f"**{label}**")
    st.audio((folder / f"{key}.flac").read_bytes(), format="audio/flac")


@st.cache_data(max_entries=7, show_spinner="Running the trained M3 network…")
def run_m3(key, expected_sha):
    folder = ROOT / "samples" / key
    checkpoint = RESULTS / "m3.pt"
    if digest(checkpoint) != expected_sha:
        raise ValueError("The published checkpoint and sample versions differ.")
    scale = json.loads((folder / "metadata.json").read_text())["stereo_gain"]
    x, d = [sf.read(folder / f"{track}.flac", dtype="float32")[0] / scale
            for track in ("M0", "full_removed")]
    y, removed, curve = predict(x, d, load_net(checkpoint))
    check_pair(x, y, removed)
    buffer = BytesIO()
    sf.write(buffer, scale*y, RATE, format="WAV", subtype="PCM_24")
    return buffer.getvalue(), curve


def gain_figure(curve):
    fig = Figure(figsize=(10.2, 2.55), layout="constrained")
    ax = fig.subplots()
    end = (len(curve)-1)*HOP/RATE
    colors = LinearSegmentedColormap.from_list("gains", ["#fbf6e7", "#5ec3a5", "#073951"])
    im = ax.imshow(curve.T, aspect="auto", origin="lower", vmin=0, vmax=1,
                   extent=[0, end, 0, 6], cmap=colors, interpolation="nearest")
    ax.set_yticks(np.arange(6)+.5, ["0–125", "125–250", "250–500", "500–1k", "1k–2k", "2k–24k"])
    ax.set(xlabel="Time in excerpt (s)", ylabel="Band (Hz)")
    ax.tick_params(colors=NAVY, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, label="Gain", ticks=[0, .5, 1])
    return fig


def listen():
    key = st.selectbox("Passage", list(TITLES), format_func=TITLES.get)
    folder = ROOT / "samples" / key
    meta = json.loads((folder / "metadata.json").read_text())
    methods = [m for m in METHODS if m != "M0" and (folder / f"{m}.flac").exists()]
    method = st.radio("Treatment", methods, format_func=METHODS.get, horizontal=True)
    if key.startswith("t"):
        r = next(r for r in read_rows("metrics.csv") if r["id"] == key and r["method"] == method)
        a, b, c = st.columns(3)
        a.metric("Active improvement", f"{float(r['improvement_db']):+.2f} dB")
        b.metric("Rest change", f"{float(r['rest_change_pct']):.2f}%" if r["rest_change_pct"] else "No settled rest")
        c.metric("Background-only change", f"{float(r['background_only_change_pct']):.2f}%")
        st.caption("Higher improvement means closer to the ideal. Smaller changes mean less damage.")
    else:
        st.info("Musopen Symphony · Listening only. No isolated reference exists for this recording.")
    a, b = st.columns(2)
    with a:
        player(folder, "M0", "Original mix")
        if (folder / "ideal.flac").exists():
            player(folder, "ideal", "Ideal accompaniment")
    with b:
        player(folder, method, METHODS[method] + " accompaniment")
        player(folder, method+"_removed", "Removed signal")
    st.caption("48 kHz stereo  ·  Same playback gain on all tracks. Pause one player before starting another.")
    if method == "M3":
        st.divider()
        st.subheader("Run the gain network")
        st.write("Replay inference using the supplied mix and frozen section estimate. Darker cells indicate more subtraction.")
        if st.button("Run M3 on this passage", type="primary"):
            wav, curve = run_m3(key, meta["m3_sha256"])
            st.pyplot(gain_figure(curve))
            st.audio(wav)
            st.download_button("Download this render", wav, f"{key}-M3.wav", "audio/wav")
            st.caption("The demo uses the 16-bit listening files. Published scores use the original floating-point estimates.")


def compare():
    split = st.radio("Evaluation set", list(SPLITS), format_func=SPLITS.get, horizontal=True)
    rows = [r for r in read_rows("summary.csv") if r["split"] == split]
    st.subheader(SPLITS[split])
    st.caption(f"{rows[0]['n_active']} active passages  ·  {rows[0]['n_rest']} with settled rests. "
               "The two Mozart sets are from the same recording.")
    table = []
    for r in rows:
        table.append({"Treatment": METHODS[r["method"]],
                      "Median dB ↑": round(float(r["median_db"]), 3),
                      "Worst dB ↑": round(float(r["worst_db"]), 3),
                      "Rest % ↓": round(float(r["median_rest_pct"]), 2),
                      "B only % ↓": round(float(r["median_background_only_pct"]), 2),
                      "Improved": int(r["positive"])})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Changes are RMS percentages. B only feeds the orchestra without clarinets into the separator.")
    st.image(str(RESULTS / "mozart.png"))
    st.download_button("All passage scores", (RESULTS / "metrics.csv").read_bytes(), "metrics.csv", "text/csv")


def training():
    info = json.loads((RESULTS / "training.json").read_text())
    a, b, c = st.columns(3)
    a.metric("Trainable parameters", f"{info['parameters']:,}")
    b.metric("Selected epoch", f"{info['best_epoch']} of {info['epochs']}")
    c.metric("Best validation loss", f"{info['best_validation']:.6f}")
    st.subheader("From a frozen estimate to six gains")
    st.write("X-UMX estimates the section once. The MLP reads 30 features per frame and predicts one "
             "gain for each frequency band. Both channels share the gains.")
    st.image(str(RESULTS / "training.png"))
    st.write("Each curve uses its own vertical scale. The dashed line selects the lowest validation loss "
             "on Tchaikovsky. Mozart supplied no training or checkpoint selection data.")
    st.download_button("Download the study", (ROOT / "Report.pdf").read_bytes(), "Report.pdf", "application/pdf")


st.caption("VIRTUAL ORCHESTRA    /    AUDIO RESEARCH")
st.title("Clarinet listening lab")
st.write("How much of the estimated clarinet section should we remove from a stereo orchestra?")
page = st.segmented_control("View", ["Listen", "Compare", "Training"], default="Listen",
                            selection_mode="single", label_visibility="collapsed")
{"Listen": listen, "Compare": compare, "Training": training}[page or "Listen"]()
st.divider()
st.caption("The Spheres · Colibrì Ensemble · CC BY-SA 4.0 adapted excerpts   /   Brahms · Musopen Symphony")
st.markdown("[Audio credits](https://github.com/Richard-ljm/Virtual-Orchestra/blob/main/CREDITS.md)")
