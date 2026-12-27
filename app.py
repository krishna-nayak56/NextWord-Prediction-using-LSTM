import pickle
import html
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="NextWord | AI Writing Lab",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "lstm_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN_PATH = BASE_DIR / "max_len.pkl"


# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080b14;
    --surface: #101827;
    --surface2: #151f31;
    --border: #25334a;
    --text: #edf2ff;
    --muted: #8c9bb3;
    --purple: #9b8cff;
    --cyan: #54e1d0;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, #25204a 0%, transparent 34%),
        radial-gradient(ellipse at 90% 30%, #102c3a 0%, transparent 35%),
        var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0c1320;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(38px, 5vw, 60px);
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -2.5px;
    color: #ffffff;
    margin-bottom: 12px;
}

.gradient {
    background: linear-gradient(
        100deg,
        #a99aff,
        #6edcf0,
        #62e6c8
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.8;
    max-width: 720px;
}

.eyebrow {
    color: var(--cyan);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 14px;
}

.metric-card {
    background: linear-gradient(145deg, #162338, #101927);
    border: 1px solid #2b3b55;
    border-radius: 17px;
    padding: 22px;
    min-height: 115px;
    transition: 0.25s ease;
}

.metric-card:hover {
    border-color: #8178d9;
    transform: translateY(-3px);
}

.metric-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #91a5c1;
    text-transform: uppercase;
}

.metric-number {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 700;
    color: white;
    margin-top: 9px;
}

.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 27px;
    font-weight: 700;
    color: #f4f6ff;
    margin-top: 20px;
}

.section-caption {
    color: var(--muted);
    font-size: 13px;
    margin-top: 5px;
    margin-bottom: 20px;
}

.input-panel {
    background: linear-gradient(145deg, #131f32, #101725);
    border: 1px solid #2b3c56;
    border-radius: 18px;
    padding: 24px;
}

.result-card {
    background: linear-gradient(110deg, #1a2341, #12313b);
    border: 1px solid #495c91;
    border-radius: 15px;
    padding: 18px 22px;
    margin-bottom: 10px;
    transition: 0.2s ease;
}

.result-card:hover {
    border-color: #8d85f5;
    transform: translateX(4px);
}

.result-label {
    font-size: 10px;
    font-weight: 700;
    color: #a99cff;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.result-word {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
    color: #ffffff;
}

.generated-card {
    background: linear-gradient(130deg, #1c2041, #12353d);
    border: 1px solid #5264a1;
    border-radius: 18px;
    padding: 25px;
    margin-top: 12px;
    line-height: 2;
    font-size: 17px;
    color: #f4f6ff;
}

.generated-label {
    color: #a99cff;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.info-card {
    background: #121d2d;
    border: 1px solid #283750;
    border-radius: 14px;
    padding: 17px;
    margin-bottom: 10px;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: 11px;
    padding: 40px 10px 10px;
    letter-spacing: 1px;
}

.stButton > button {
    background: linear-gradient(100deg, #9988ff, #57ddcd);
    color: #09111c;
    border: none;
    border-radius: 11px;
    height: 47px;
    font-weight: 800;
    transition: 0.2s ease;
}

.stButton > button:hover {
    filter: brightness(1.12);
    color: #09111c;
    border: none;
    transform: translateY(-2px);
}

.stTextArea textarea {
    background: #0d1828 !important;
    color: white !important;
    border: 1px solid #334966 !important;
    border-radius: 12px !important;
    font-size: 15px !important;
}

.stTextArea textarea:focus {
    border-color: #9b8cff !important;
    box-shadow: 0 0 0 1px #9b8cff !important;
}

.stSlider [data-testid="stThumbValue"] {
    color: #a99cff;
}

[data-testid="stMetricValue"] {
    color: white;
}

hr {
    border-color: #25334a;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_assets():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(MAX_LEN_PATH, "rb") as f:
        max_len = pickle.load(f)

    if isinstance(max_len, (list, tuple, np.ndarray)):
        max_len = int(np.asarray(max_len).reshape(-1)[0])
    else:
        max_len = int(max_len)

    return model, tokenizer, max_len


try:
    model, tokenizer, max_len = load_assets()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================================
# SESSION STATE
# =====================================================

if "predictions" not in st.session_state:
    st.session_state.predictions = []

if "generated_text" not in st.session_state:
    st.session_state.generated_text = ""

if "input_text" not in st.session_state:
    st.session_state.input_text = ""


# =====================================================
# PREDICTION FUNCTIONS
# =====================================================

def predict_next_words(text, top_k=5):

    sequence = tokenizer.texts_to_sequences([text])[0]

    if not sequence:
        return []

    padded = pad_sequences(
        [sequence],
        maxlen=max_len,
        padding="pre",
        truncating="pre"
    )

    predictions = model.predict(
        padded,
        verbose=0
    )[0]

    valid_ids = [
        i for i in range(1, len(predictions))
        if i in tokenizer.index_word
    ]

    ranked_ids = sorted(
        valid_ids,
        key=lambda i: predictions[i],
        reverse=True
    )[:top_k]

    return [
        (
            tokenizer.index_word[i],
            int(i),
            float(predictions[i])
        )
        for i in ranked_ids
    ]


def generate_text(seed_text, number_of_words):

    generated = seed_text.strip()
    current_text = generated

    for _ in range(number_of_words):

        results = predict_next_words(
            current_text,
            top_k=1
        )

        if not results:
            break

        next_word = results[0][0]

        generated += " " + next_word
        current_text += " " + next_word

    return generated


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="font-family:Space Grotesk;font-size:25px;font-weight:700;">
        ✦ Next<span style="color:#9b8cff;">Word</span>
    </div>
    <div style="color:#7f91ad;font-size:10px;letter-spacing:3px;margin-top:5px;">
        AI WRITING LAB
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown("### ◈ MODEL INFORMATION")

    st.markdown("""
    <div class="info-card">
        <div style="color:#8c9bb3;font-size:11px;">ARCHITECTURE</div>
        <b>LSTM Neural Network</b>
    </div>
    <div class="info-card">
        <div style="color:#8c9bb3;font-size:11px;">EMBEDDING DIMENSION</div>
        <b>50</b>
    </div>
    <div class="info-card">
        <div style="color:#8c9bb3;font-size:11px;">LSTM UNITS</div>
        <b>128</b>
    </div>
    <div class="info-card">
        <div style="color:#8c9bb3;font-size:11px;">TASK</div>
        <b>Next-Word Prediction</b>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ◈ MODEL PIPELINE")

    st.caption("""
    01  Input Text

    ↓

    02  Tokenization

    ↓

    03  Sequence Padding

    ↓

    04  Embedding Layer

    ↓

    05  LSTM Layer

    ↓

    06  Dense + Softmax

    ↓

    07  Next Word
    """)

    st.divider()

    st.markdown("### ◈ TECHNOLOGY")

    st.caption("""
    Python · TensorFlow · Keras · NumPy · Streamlit
    """)

    st.markdown(
        "<div style='color:#667994;font-size:10px;margin-top:30px;'>"
        "BUILT FOR EXPLORING SEQUENTIAL LEARNING"
        "</div>",
        unsafe_allow_html=True
    )


# =====================================================
# HERO SECTION
# =====================================================

st.markdown(
    '<div class="eyebrow">✦ SEQUENTIAL INTELLIGENCE / 001</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero">Predict the <span class="gradient">'
    'next word.</span></div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="subtitle">
An LSTM-powered language model that learns sequential
patterns from text and predicts what word is most likely
to come next. Explore how neural networks understand
the context of language.
</div>
""", unsafe_allow_html=True)

st.write("")
st.write("")


# =====================================================
# METRICS
# =====================================================

vocab_size = len(tokenizer.word_index)
output_size = int(model.output_shape[-1])

c1, c2, c3 = st.columns(3)

metrics = [
    (c1, "VOCABULARY SIZE", f"{vocab_size:,}"),
    (c2, "SEQUENCE LENGTH", f"{max_len:,}"),
    (c3, "OUTPUT CLASSES", f"{output_size:,}")
]

for col, label, value in metrics:

    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-number">{value}</div>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# PREDICTION WORKSPACE
# =====================================================

st.write("")

st.markdown(
    '<div class="section-heading">Explore the model</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">'
    'Enter a sentence and let your LSTM predict what comes next.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    st.markdown("#### ✦ Your input")

    text_input = st.text_area(
        "Start writing",
        placeholder="Example: The best way to learn something new is...",
        height=125,
        label_visibility="collapsed",
        key="user_input"
    )

    col1, col2 = st.columns(2)

    with col1:
        top_k = st.slider(
            "Number of predictions",
            min_value=3,
            max_value=10,
            value=5
        )

    with col2:
        generation_length = st.slider(
            "Words to generate",
            min_value=1,
            max_value=30,
            value=10
        )

    predict_col, generate_col = st.columns(2)

    with predict_col:
        predict_clicked = st.button(
            "✦ Predict next word",
            use_container_width=True
        )

    with generate_col:
        generate_clicked = st.button(
            "✧ Generate continuation",
            use_container_width=True
        )


# =====================================================
# PREDICTION ACTION
# =====================================================

if predict_clicked or generate_clicked:

    st.session_state.predictions = []
    st.session_state.generated_text = ""

    if not text_input.strip():

        st.warning("Please enter a sentence first.")

    else:

        try:

            with st.spinner("Your LSTM is analyzing the sequence..."):

                results = predict_next_words(
                    text_input,
                    top_k=top_k
                )

                if not results:

                    st.warning(
                        "No known words found. Try a different sentence."
                    )

                else:

                    st.session_state.predictions = results
                    st.session_state.input_text = text_input

                    if generate_clicked:

                        st.session_state.generated_text = generate_text(
                            text_input,
                            generation_length
                        )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# =====================================================
# PREDICTION RESULTS
# =====================================================

if st.session_state.predictions:

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-heading">Prediction results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="section-caption">Input sequence: '
        f'"{html.escape(st.session_state.input_text)}"</div>',
        unsafe_allow_html=True
    )

    st.markdown("#### Most probable next words")

    for rank, (word, word_id, confidence) in enumerate(
        st.session_state.predictions,
        start=1
    ):

        col1, col2 = st.columns([4, 1])

        with col1:

            safe_word = html.escape(word)

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">
                    OPTION {rank:02d}
                </div>
                <div class="result-word">{safe_word}</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.metric(
                "Probability",
                f"{confidence:.2%}"
            )

            st.progress(
                min(max(confidence, 0.0), 1.0)
            )


# =====================================================
# GENERATED TEXT
# =====================================================

if st.session_state.generated_text:

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-heading">Generated continuation</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">'
        'Your input extended through iterative next-word predictions.'
        '</div>',
        unsafe_allow_html=True
    )

    safe_generated = html.escape(
        st.session_state.generated_text
    )

    st.markdown(f"""
    <div class="generated-card">
        <div class="generated-label">✦ GENERATED TEXT</div>
        {safe_generated}
    </div>
    """, unsafe_allow_html=True)

    st.code(
        st.session_state.generated_text,
        language="text"
    )


# =====================================================
# ABOUT THE PROJECT
# =====================================================

st.write("")
st.divider()

with st.expander("About this project"):

    st.markdown("""
    ### How does it work?

    This project uses a Long Short-Term Memory (LSTM)
    neural network to learn patterns in sequential text.

    **The prediction process:**

    1. The user enters a sequence of words.
    2. The tokenizer converts words into numerical tokens.
    3. Padding prepares the sequence for the model.
    4. The embedding layer represents words as vectors.
    5. The LSTM processes sequential information.
    6. Dense and Softmax layers produce next-word probabilities.
    7. The application displays the most probable predictions.

    **Technology stack**

    - Python
    - TensorFlow and Keras
    - NumPy
    - Streamlit
    - Pickle
    """)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    ✦ NEXTWORD · LSTM NEXT-WORD PREDICTION<br><br>
    BUILT WITH PYTHON · TENSORFLOW · KERAS · STREAMLIT
</div>
""", unsafe_allow_html=True)