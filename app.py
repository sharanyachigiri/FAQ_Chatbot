import json
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQs
with open("faqs.json", "r") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# Convert questions into vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# Streamlit UI
st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖")

st.title("🤖 AI FAQ Chatbot")
st.write("Ask any question related to the FAQs.")

user_input = st.text_input("Enter your question")

if st.button("Ask"):
    if user_input.strip() == "":
        st.warning("Please enter a question.")
    else:
        user_vector = vectorizer.transform([user_input])
        similarity = cosine_similarity(user_vector, question_vectors)

        best_match = similarity.argmax()

        if similarity[0][best_match] > 0.30:
            st.success(answers[best_match])
        else:
            st.error("Sorry, I couldn't find an answer.")