import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Input
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="SMS AI Keyboard", page_icon="📱")

# 1. Load resources
@st.cache_resource
def load_data():
    model = Sequential([
        Input(shape=(30,)),
        Embedding(input_dim=10001, output_dim=100),
        LSTM(128, return_sequences=True),
        LSTM(128),
        Dense(10001, activation='softmax')
    ])
    model.load_weights('model_weights.weights.h5')
    with open('tokenizer_v4.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_data()

# 2. Initialize Session State
if 'text_content' not in st.session_state:
    st.session_state.text_content = ""

# 3. Callback Functions
def handle_suggestion(word):
    # Adds the word and a space to the state
    st.session_state.text_content = st.session_state.text_content.strip() + " " + word + " "

def clear_text():
    st.session_state.text_content = ""

# 4. UI Layout
st.title("⚡ NextWord AI")
st.write("Smart AI model that predicts your next word instantly")

# The 'key' binds the text_input directly to st.session_state.text_content
st.text_input("Type your message:", key="text_content")

current_text = st.session_state.text_content.strip()

if current_text:
    # Preprocessing
    token_list = tokenizer.texts_to_sequences([current_text.lower()])[0]
    token_list = pad_sequences([token_list], maxlen=30, padding='pre')
    
    # Prediction
    preds = model.predict(token_list, verbose=0)[0]
    top_3_indices = np.argsort(preds)[-3:][::-1]
    
    suggestions = []
    for index in top_3_indices:
        for word, idx in tokenizer.word_index.items():
            if idx == index:
                suggestions.append(word)
                break
    
    # 5. Interactive Buttons
    st.write("### Suggestions:")
    cols = st.columns(3)
    for i, suggestion in enumerate(suggestions):
        cols[i].button(suggestion, on_click=handle_suggestion, args=(suggestion,), use_container_width=True)

st.markdown("---")
# Clear button using a callback
st.button("Clear Message", on_click=clear_text)