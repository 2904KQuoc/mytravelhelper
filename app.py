"""MyTravelHelper - Streamlit user interface.

Run locally with:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from mytravelhelper import (analyze_request, analyze_review,
                            detect_topics, detect_topics_batch,
                            topic_frequency)
from mytravelhelper.config import ALL_MODELS
from mytravelhelper.samples import SAMPLE_REQUESTS, SAMPLE_REVIEWS

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

SENTIMENT_ICON = {"POSITIVE": "🟢", "Positive": "🟢", "NEGATIVE": "🔴",
                  "Negative": "🔴", "Neutral": "⚪"}


def show_review_result(text: str) -> None:
    with st.spinner("Analyzing review... (first run loads the models)"):
        result = analyze_review(text)
        topics = detect_topics(text)
    overall = result["overall"]
    st.metric("Overall sentiment",
              f"{SENTIMENT_ICON.get(overall['label'], '')} {overall['label']}",
              f"confidence {overall['score']:.2f}", delta_color="off")

    st.subheader("Aspect-based sentiment")
    if result["aspects"]:
        cols = st.columns(len(result["aspect_summary"]))
        for col, (aspect, label) in zip(cols, result["aspect_summary"].items()):
            col.metric(aspect.title(), f"{SENTIMENT_ICON.get(label, '')} {label}")
        st.dataframe(pd.DataFrame(result["aspects"]), hide_index=True,
                     width="stretch")
    else:
        st.info("No aspect (price, service, rooms, food, location, "
                "cleanliness) was mentioned.")

    st.subheader("Topics mentioned")
    if topics:
        st.dataframe(pd.DataFrame(topics), hide_index=True)
    else:
        st.info("No topic passed the confidence threshold.")


def show_request_result(text: str) -> None:
    with st.spinner("Understanding your request..."):
        result = analyze_request(text)
    st.metric("Detected intent", result["intent"],
              f"score {result['intents'][0]['score']:.2f}", delta_color="off")
    st.write("Other candidate intents")
    st.dataframe(pd.DataFrame(result["intents"]), hide_index=True)
    st.subheader("Extracted entities")
    if result["entities"]:
        st.dataframe(pd.DataFrame(result["entities"]), hide_index=True)
    else:
        st.info("No entity found.")


def show_batch_result(reviews: list) -> None:
    with st.spinner(f"Analyzing {len(reviews)} reviews..."):
        topics = detect_topics_batch(reviews)
        rows = []
        for text, review_topics in zip(reviews, topics):
            res = analyze_review(text)
            rows.append({
                "review": text,
                "sentiment": res["overall"]["label"],
                "aspects": ", ".join(f"{a}: {s}" for a, s
                                     in res["aspect_summary"].items()),
                "topics": ", ".join(t["topic"] for t in review_topics),
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    freq = topic_frequency(topics)
    if freq:
        st.subheader("Topic frequency")
        st.bar_chart(pd.Series(freq, name="reviews").sort_values(ascending=False))


def main() -> None:
    st.title("🧳 MyTravelHelper")
    st.caption("Travel assistant powered by free Hugging Face models "
               "running locally on CPU (transformers).")
    with st.sidebar:
        st.header("Models in use")
        for key, repo in ALL_MODELS.items():
            st.markdown(f"**{key}**: [{repo}](https://huggingface.co/{repo})")

    tab_review, tab_request, tab_batch = st.tabs(
        ["📝 Review analysis", "💬 Travel request", "📊 Batch reviews"])

    with tab_review:
        text = st.text_area("Enter a travel review (English)",
                            value=SAMPLE_REVIEWS[3], height=120,
                            key="review_text")
        if st.button("Analyze review", key="btn_review") and text.strip():
            show_review_result(text)

    with tab_request:
        text = st.text_area("Enter your travel request (English)",
                            value=SAMPLE_REQUESTS[0], height=100,
                            key="request_text")
        if st.button("Analyze request", key="btn_request") and text.strip():
            show_request_result(text)

    with tab_batch:
        raw = st.text_area("One review per line", key="batch_text",
                           value="\n".join(SAMPLE_REVIEWS), height=200)
        if st.button("Analyze all", key="btn_batch"):
            reviews = [line.strip() for line in raw.splitlines() if line.strip()]
            if reviews:
                show_batch_result(reviews)


main()
