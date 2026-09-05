import re
import warnings

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")

for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass


class ProjectTopicRecommender:
    """Content-based recommender that matches student profiles to project topics."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

        self.topics_df = self.load_topics()
        self.students_df = self.load_students()

        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
        self.topic_vectors = self.create_topic_vectors()

    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        tokens = nltk.word_tokenize(text)
        tokens = [
            self.lemmatizer.lemmatize(tok)
            for tok in tokens
            if tok not in self.stop_words and len(tok) > 2
        ]
        return " ".join(tokens)

    def load_topics(self):
        data = {
            "topic_id": [f"T{str(i).zfill(3)}" for i in range(1, 11)],
            "title": [
                "AI-Powered Chatbot for Mental Health Support",
                "Predictive Maintenance Using Machine Learning",
                "Real-Time Object Detection for Autonomous Vehicles",
                "Fraud Detection in Financial Transactions",
                "Sentiment Analysis on Social Media Data",
                "Smart Agriculture Using IoT and AI",
                "Healthcare Diagnosis with Deep Learning",
                "Recommendation System for E-Commerce",
                "Natural Language Processing for Customer Support",
                "Energy Consumption Prediction Using Time Series",
            ],
            "domain": [
                "Healthcare", "Industrial", "Automotive", "Finance",
                "Social Media", "Agriculture", "Healthcare", "E-Commerce",
                "Customer Service", "Energy",
            ],
            "tech_stack": [
                ["Python", "NLP", "Transformers", "Flask"],
                ["Python", "Scikit-learn", "XGBoost", "Pandas"],
                ["Python", "TensorFlow", "OpenCV", "YOLO"],
                ["Python", "PyTorch", "Scikit-learn", "Pandas"],
                ["Python", "NLP", "NLTK", "spaCy"],
                ["Python", "IoT", "TensorFlow", "Raspberry Pi"],
                ["Python", "Deep Learning", "PyTorch", "Medical Imaging"],
                ["Python", "Recommendation", "Scikit-learn", "Django"],
                ["Python", "NLP", "Transformers", "Flask"],
                ["Python", "Time Series", "ARIMA", "Prophet"],
            ],
            "difficulty": [
                "Intermediate", "Advanced", "Advanced", "Intermediate",
                "Beginner", "Intermediate", "Advanced", "Intermediate",
                "Beginner", "Intermediate",
            ],
            "duration": [
                "4 weeks", "6 weeks", "8 weeks", "4 weeks", "3 weeks",
                "6 weeks", "8 weeks", "4 weeks", "3 weeks", "6 weeks",
            ],
        }
        df = pd.DataFrame(data)
        df["combined_text"] = (
            df["title"] + " " + df["domain"] + " " +
            df["tech_stack"].apply(lambda x: " ".join(x))
        )
        df["clean_text"] = df["combined_text"].apply(self.preprocess_text)
        return df

    def load_students(self):
        data = {
            "student_id": ["S001", "S002", "S003", "S004", "S005"],
            "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
            "interests": [
                ["Healthcare", "NLP", "Chatbot"],
                ["Finance", "Prediction", "ML"],
                ["Automotive", "Computer Vision", "AI"],
                ["E-Commerce", "Recommendation", "Python"],
                ["Social Media", "NLP", "Sentiment Analysis"],
            ],
            "skills": [
                ["Python", "NLP", "Transformers"],
                ["Python", "Scikit-learn", "Pandas"],
                ["Python", "TensorFlow", "OpenCV"],
                ["Python", "Django", "ML"],
                ["Python", "NLTK", "Data Analysis"],
            ],
            "experience_level": [
                "Intermediate", "Advanced", "Advanced", "Intermediate", "Beginner",
            ],
        }
        df = pd.DataFrame(data)
        df["profile_text"] = (
            df["interests"].apply(lambda x: " ".join(x)) + " " +
            df["skills"].apply(lambda x: " ".join(x))
        )
        df["clean_profile"] = df["profile_text"].apply(self.preprocess_text)
        return df

    def create_topic_vectors(self):
        return self.vectorizer.fit_transform(self.topics_df["clean_text"])

    def recommend_for_student(self, student_id, top_n=5):
        if student_id not in self.students_df["student_id"].values:
            return f"Student {student_id} not found"

        student = self.students_df[self.students_df["student_id"] == student_id].iloc[0]
        student_vector = self.vectorizer.transform([student["clean_profile"]])

        similarities = cosine_similarity(student_vector, self.topic_vectors)[0]
        top_indices = np.argsort(similarities)[::-1][:top_n]

        recommendations = []
        for idx in top_indices:
            topic = self.topics_df.iloc[idx]
            recommendations.append({
                "topic_id": topic["topic_id"],
                "title": topic["title"],
                "domain": topic["domain"],
                "difficulty": topic["difficulty"],
                "duration": topic["duration"],
                "tech_stack": topic["tech_stack"],
                "similarity_score": round(float(similarities[idx]), 3),
            })
        return recommendations

    def filter_by_difficulty(self, recommendations, level):
        return [rec for rec in recommendations if rec["difficulty"] == level]

    def filter_by_domain(self, recommendations, domain):
        return [rec for rec in recommendations if rec["domain"] == domain]

    def get_topic_details(self, topic_id):
        topic = self.topics_df[self.topics_df["topic_id"] == topic_id]
        if len(topic) == 0:
            return "Topic not found"
        return topic.iloc[0].to_dict()

    def trend_analysis(self):
        """Summarize the most common domains and technologies across the
        entire topic catalog -- a simple view of what's 'trending'."""
        domain_counts = self.topics_df["domain"].value_counts()

        all_tech = [tech for stack in self.topics_df["tech_stack"] for tech in stack]
        tech_counts = pd.Series(all_tech).value_counts()

        difficulty_counts = self.topics_df["difficulty"].value_counts()

        return {
            "top_domains": domain_counts.to_dict(),
            "top_technologies": tech_counts.head(5).to_dict(),
            "difficulty_breakdown": difficulty_counts.to_dict(),
        }

    def cluster_topics(self, n_clusters=3):
        """Group topics into clusters of similar content using KMeans on
        the same TF-IDF vectors used for recommendations."""
        n_clusters = min(n_clusters, len(self.topics_df))
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(self.topic_vectors)

        clustered = {}
        for label, title in zip(labels, self.topics_df["title"]):
            clustered.setdefault(int(label), []).append(title)
        return clustered


def print_recommendations(recommendations, heading):
    print(f"\n{heading}")
    print("=" * 60)
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['title']}")
        print(f"   Domain: {rec['domain']}")
        print(f"   Difficulty: {rec['difficulty']}")
        print(f"   Duration: {rec['duration']}")
        print(f"   Tech Stack: {', '.join(rec['tech_stack'])}")
        print(f"   Match Score: {rec['similarity_score'] * 100:.1f}%")


def main():
    recommender = ProjectTopicRecommender()

    student_id = "S001"
    recommendations = recommender.recommend_for_student(student_id, top_n=5)
    print_recommendations(
        recommendations, f"AI Project Topic Recommendations for Student {student_id}"
    )

    advanced_recs = recommender.filter_by_difficulty(recommendations, "Advanced")
    print("\n\nFiltered by Difficulty (Advanced):")
    print("=" * 60)
    if advanced_recs:
        for i, rec in enumerate(advanced_recs, 1):
            print(f"{i}. {rec['title']} ({rec['domain']})")
    else:
        print("No Advanced-difficulty topics in this student's top matches.")

    trends = recommender.trend_analysis()
    print("\n\nTrend Analysis (across full topic catalog):")
    print("=" * 60)
    print("Top domains:", trends["top_domains"])
    print("Top technologies:", trends["top_technologies"])
    print("Difficulty breakdown:", trends["difficulty_breakdown"])

    clusters = recommender.cluster_topics(n_clusters=3)
    print("\n\nTopic Clustering (KMeans, 3 clusters):")
    print("=" * 60)
    for cluster_id, titles in sorted(clusters.items()):
        print(f"\nCluster {cluster_id}:")
        for t in titles:
            print(f"  - {t}")

    print("\n\nRecommendations for all students (top 3 each):")
    print("=" * 60)
    for sid in recommender.students_df["student_id"]:
        recs = recommender.recommend_for_student(sid, top_n=3)
        name = recommender.students_df.loc[
            recommender.students_df["student_id"] == sid, "name"
        ].values[0]
        top_titles = ", ".join(r["title"] for r in recs)
        print(f"{sid} ({name}): {top_titles}")


if __name__ == "__main__":
    main()
