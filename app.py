import streamlit as st
import joblib

# 1. የገጽ ዝግጅት እና ዲዛይን
st.set_page_config(page_title="Sentiment AI", page_icon="🧠", layout="centered")

# የዲዛይን ስታይል (CSS) - መልክ እንዲኖረው
st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .stTextArea textarea { border: 2px solid #4A90E2; border-radius: 10px; }
    .stButton button { background-color: #4A90E2; color: white; border-radius: 20px; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# 2. ሞዴሉን እና ቬክተራይዘሩን መጫን
@st.cache_resource # ሞዴሉ አንዴ ብቻ እንዲጫንና አፑ ፈጣን እንዲሆን ይረዳል
def load_model():
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

try:
    model, vectorizer = load_model()

    # 3. የዌብ ገጹ ይዘት
    st.markdown("<h1 style='text-align: center; color: #4A90E2;'>🎭 Sentiment Analysis AI</h1>", unsafe_allow_html=True)
    st.write("---")
    st.info("ይህ ሲስተም ሰው ሰራሽ አስተውሎትን (AI) በመጠቀም የጽሁፎችን ስሜት ይለያል።")

    user_input = st.text_area("አስተያየትዎን እዚህ ያስገቡ (በእንግሊዝኛ):", height=150, placeholder="ለምሳሌ: I love this project!")

    if st.button("ስሜቱን ተንብይ"):
        if user_input.strip():
            # ትንበያ
            vec = vectorizer.transform([user_input])
            prediction = model.predict(vec)[0]

            # ውጤቱን በሚያምር ሁኔታ ማሳየት
            st.write("---")
            st.subheader("የትንተና ውጤት:")

            if prediction == 'positive':
                st.success(f"**POSITIVE** (አዎንታዊ) ስሜት ነው! 😊")
                st.balloons()
            elif prediction == 'negative':
                st.error(f"**NEGATIVE** (አሉታዊ) ስሜት ነው! 😞")
            else:
                st.info(f"**NEUTRAL** (ገለልተኛ) ስሜት ነው! 😐")
        else:
            st.warning("እባክዎ መጀመሪያ ጽሁፍ ያስገቡ!")

except Exception as e:
    st.error(f"ስህተት ተከስቷል: {e}")
