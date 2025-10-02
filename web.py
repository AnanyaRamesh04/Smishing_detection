import streamlit as st
import joblib
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# Load the trained model and TF-IDF vectorizer
model = joblib.load('smishing_model.pkl')
tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Text preprocessing function (same as used during model training)
def preprocess_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'http\S+|www\S+', '', text)  # Remove URLs
    text = re.sub(r'[^a-z\s]', '', text)  # Remove special characters and numbers
    tokens = word_tokenize(text)  # Tokenize text
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]  # Remove stopwords
    return ' '.join(tokens)

# Streamlit App UI
st.title("Smishing Detection Chat")

# Initialize session state for storing chat history (Normal and Smishing messages)
if "normal_messages" not in st.session_state:
    st.session_state.normal_messages = []

if "smish_messages" not in st.session_state:
    st.session_state.smish_messages = []

# Input for message from the user
user_input = st.text_input("Enter your message:", "")

# Process when the user sends a message
if st.button("Send Message"):
    if user_input:
        # Preprocess the message and predict
        preprocessed_message = preprocess_text(user_input)
        tfidf_features = tfidf_vectorizer.transform([preprocessed_message])
        prediction = model.predict(tfidf_features)[0]

        # Classify the message
        if prediction == 0:  # Normal message
            st.session_state.normal_messages.append(user_input)
        else:  # Smishing message
            st.session_state.smish_messages.append(user_input)

# Create tabs for displaying Normal and Smishing messages
tab1, tab2 = st.tabs(["Normal Messages", "Smish Messages"])

# Display messages in the "Normal Messages" tab
with tab1:
    st.header("Normal Messages")
    if st.session_state.normal_messages:
        for msg in st.session_state.normal_messages:
            st.markdown(f'<div style="text-align: left; background-color: #e0f7fa; border-radius: 10px; padding: 10px; margin: 5px;">{msg}</div>', unsafe_allow_html=True)
    else:
        st.write("No normal messages detected.")

# Display messages in the "Smish Messages" tab
with tab2:
    st.header("Smish Messages")
    if st.session_state.smish_messages:
        for msg in st.session_state.smish_messages:
            st.markdown(f'<div style="text-align: right; background-color: #f1f1f1; border-radius: 10px; padding: 10px; margin: 5px;">{msg}</div>', unsafe_allow_html=True)
    else:
        st.write("No smishing messages detected.")