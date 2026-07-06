import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# ------------------------------
# Load Files
# ------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("gru_model.keras")

@st.cache_resource
def load_tokenizer():
    with open("tokenizer.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_config():
    with open("config.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_labels():
    with open("label_mapping.pkl", "rb") as f:
        return pickle.load(f)


model = load_model()
tokenizer = load_tokenizer()
config = load_config()
label_mapping = load_labels()

MAX_LENGTH = config["max_length"]

# ------------------------------
# Prediction Function
# ------------------------------
def predict_email(text):
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    probability = model.predict(padded, verbose=0)[0][0]

    prediction = 1 if probability >= 0.5 else 0
    label = label_mapping[prediction]

    confidence = probability if prediction == 1 else (1 - probability)

    return label, confidence

# ------------------------------
# UI
# ------------------------------
st.title("📧 Email Spam Classifier")
st.write(
    "Enter the email message below and click **Predict** to check whether it is Spam or Ham."
)

email_text = st.text_area(
    "Email Text",
    height=220,
    placeholder="Type or paste your email here..."
)

if st.button("Predict", use_container_width=True):

    if not email_text.strip():
        st.warning("Please enter an email.")
    else:
        label, confidence = predict_email(email_text)

        if label.lower() == "spam":
            st.error("🚨 Spam Email")
        else:
            st.success("✅ Ham Email")

        st.metric(
            label="Confidence",
            value=f"{confidence*100:.2f}%"
        )

        st.progress(float(confidence))

st.markdown("---")
st.caption("Built using TensorFlow GRU + Streamlit")