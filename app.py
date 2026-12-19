import streamlit as st
import joblib
import pandas as pd

model = joblib.load("sentiment_model.pkl")
vectorizer   =  joblib.load("sentiment_vectorizer.pkl")
theme_df = pd.read_csv("theme_counts.csv")

st.title("Product Review Sentiment Analyzer")

st.header("1. Check a review")
review = st.text_area("Paste a product review:")

if st.button("Analyze"):
    if review.strip()  ==  "":
        st.warning("Please type a review first.")
    else:
        vec = vectorizer.transform([review])  
        pred = model.predict(vec)[0]
        probs = model.predict_proba(vec)[0]

        if pred == "positive":
            st.success("Positive review")
        elif pred == "negative":
            st.error("Negative review")
        else:
            st.info("Neutral review")

        prob_df = pd.DataFrame(
            {"sentiment": model.classes_, "probability": probs}
        ).set_index("sentiment")
        st.bar_chart(prob_df)

st.header("2. What do unhappy customers complain about?")
st.write("Share of negative Flipkart reviews that mention each theme.")
st.bar_chart(theme_df.set_index("theme")["percent"])