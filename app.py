import streamlit as st
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# --- NLTK Setup ---
for resource in ["punkt", "punkt_tab", "stopwords"]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource, quiet=True)

# Load the trained model and TF-IDF vectorizer
model_file = "smishing_model.pkl"
tfidf_file = "tfidf_vectorizer.pkl"

model = joblib.load(model_file)
tfidf_vectorizer = joblib.load(tfidf_file)

# --- Text preprocessing function ---
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# --- Session state for navigation ---
if "page" not in st.session_state:
    st.session_state.page = "welcome"

def navigate_to(page_name):
    st.session_state.page = page_name

# --- Background settings ---
def set_background(image_url):
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image: url("{image_url}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

background_image_url = "https://www.hp.com/us-en/shop/app/assets/images/uploads/prod/Smishing%20vs%20Phishing%20vs%20Vishing1673291949782482.jpg"
default_background_color = "#000000"

def set_black_background():
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-color: {default_background_color};
            background-image: none;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# --- Query Params ---
params = st.query_params
input_text = params.get("input_text", [""])[0]

# --- Welcome Page ---
if st.session_state.page == "welcome":
    set_background(background_image_url)
    st.title("Welcome to Smishing Detection 🚀")
    st.markdown("""
        This tool helps you classify SMS messages as **Normal** or **Smishing** (phishing via SMS).
    """)

    if st.button("Proceed to Input Page"):
        navigate_to("input")

# --- Input Page ---
elif st.session_state.page == "input":
    set_background(background_image_url)
    st.title("Input Messages for Classification")

    if input_text:
        st.write(f"Input received: {input_text}")

    txt_input = st.text_area("Enter one or more messages (each message in double quotes):", "", height=150)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Classify Messages"):
            st.session_state.input_messages = txt_input
            navigate_to("result")
    with col2:
        if st.button("Back to Welcome Page"):
            navigate_to("welcome")

# --- Result Page ---
elif st.session_state.page == "result":
    set_black_background()
    st.title("Classification Results")
    messages = [msg.strip() for msg in st.session_state.input_messages.split('"') if msg.strip()]

    results = {"Normal Messages": [], "Smish Messages": []}
    for message in messages:
        preprocessed_message = preprocess_text(message)
        tfidf_features = tfidf_vectorizer.transform([preprocessed_message])
        prediction = model.predict(tfidf_features)[0]

        if prediction == 0:
            results["Normal Messages"].append(message)
        else:
            results["Smish Messages"].append(message)

    tab1, tab2 = st.tabs(["Normal Messages", "Smish Messages"])

    with tab1:
        st.header("Normal Messages")
        if results["Normal Messages"]:
            for msg in results["Normal Messages"]:
                st.markdown(f"<p style='font-size: 16px; color: #4CAF50;'>- {msg}</p>", unsafe_allow_html=True)
        else:
            st.write("No normal messages detected.")

    with tab2:
        st.header("Smish Messages")
        if results["Smish Messages"]:
            for msg in results["Smish Messages"]:
                st.markdown(f"<p style='font-size: 16px; color: #FF5733;'>- {msg}</p>", unsafe_allow_html=True)
            st.image(
                "https://cbs2iowa.com/resources/media2/16x9/full/1024/center/80/3c3db2f0-15ed-46cf-af6a-ea294be2cff2-large16x9_scamalert.JPG",
                use_column_width=True
            )
        else:
            st.write("No smish messages detected.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Back to Input Page"):
            navigate_to("input")
    with col2:
        if st.button("Back to Welcome Page"):
            navigate_to("welcome")
