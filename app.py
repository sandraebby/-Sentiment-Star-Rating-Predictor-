import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
from time import sleep
import warnings

# =========================
# 🌟 Page Config (must be first)
# =========================
st.set_page_config(page_title="Sentiment & Star Rating App", page_icon="⭐", layout="centered")

# Suppress sklearn version mismatch warnings
warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# 🎯 Load Model
# =========================
@st.cache_resource
def load_model():
    return joblib.load("sentiment_star_model.pkl")

model = load_model()

# =========================
# 💅 Custom CSS for Styling
# =========================
st.markdown("""
    <style>
        .main { background-color: #fdfdfd; }
        h1 { text-align: center; color: #333333; }
        .stTextArea textarea { border-radius: 10px; border: 2px solid #e0e0e0; }
        .stButton>button {
            background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
            color: white;
            border-radius: 10px;
            font-size: 18px;
            padding: 0.6em 1.5em;
            transition: all 0.3s ease;
            box-shadow: 0px 0px 15px rgba(102, 153, 255, 0.4);
        }
        .stButton>button:hover { transform: scale(1.05); box-shadow: 0px 0px 25px rgba(102, 153, 255, 0.8); }
        .sparkle { animation: sparkle 1.2s infinite; }
        @keyframes sparkle { 
            0% { opacity: 1; text-shadow: 0 0 5px #fff; } 
            50% { opacity: 0.5; text-shadow: 0 0 15px gold; } 
            100% { opacity: 1; text-shadow: 0 0 5px #fff; } 
        }
    </style>
""", unsafe_allow_html=True)

# =========================
# 🎨 App Title
# =========================
st.markdown("<h1>✨ Sentiment & Star Rating Predictor ✨</h1>", unsafe_allow_html=True)
st.write("Analyze customer reviews to reveal sentiment, confidence, and star rating predictions!")

# =========================
# 📝 Input Area
# =========================
user_input = st.text_area(
    "💬 Write your product review:", 
    height=150, 
    placeholder="Example: I absolutely love this product! It's amazing."
)

# =========================
# 🎯 Submit Button
# =========================
analyze = st.button("✨ Analyze Review")

if analyze:
    if user_input.strip() == "":
        st.warning("⚠️ Please type a review before analyzing.")
    else:
        with st.spinner("Analyzing your review... ✨"):
            sleep(1.5)
            
            # Use model probabilities for smoother prediction
            probabilities = model.predict_proba([user_input])[0]
            pos_prob = probabilities[1]  # Assuming label 1 = Positive
            neg_prob = probabilities[0]  # Assuming label 0 = Negative

            # Classify sentiment
            sentiment_label = "Positive 😄" if pos_prob >= 0.5 else "Negative 😞"
            confidence = max(pos_prob, neg_prob)

            # Dynamic star rating based on confidence
            stars = int(round(confidence * 5))
            stars = max(1, min(stars, 5))
            stars_display = "⭐" * stars

        # =========================
        # 🧠 Display Result
        # =========================
        st.markdown(f"<h3 class='sparkle'>🧠 Sentiment: {sentiment_label}</h3>", unsafe_allow_html=True)
        st.markdown(f"### ⭐ Star Rating: {stars_display}")
        st.markdown(f"**Confidence:** `{confidence:.2f}`")

        # Confidence chart
        st.write("### 📊 Model Confidence")
        fig, ax = plt.subplots()
        ax.bar(["Negative", "Positive"], probabilities, color=["#FF6B6B", "#4CAF50"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        st.pyplot(fig)

else:
    st.info("💡 Type your review above and click **✨ Analyze Review** to begin!")

# =========================
# 💬 Footer
# =========================
st.markdown("---")
st.caption("Built with ❤️ using Streamlit + BalancedRandomForestClassifier")
