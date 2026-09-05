# Project Report: AI Project Topic Recommender

**Task ID:** AI-SS-003
**Project:** Project Topic Recommender (Content-Based Filtering)
**Internship:** Free Online AI & Data Science Internship

---

## 1. Project Overview

This project builds a content-based recommendation system that matches
students to AI/Data Science project topics based on their stated interests
and technical skills. It uses TF-IDF vectorization and cosine similarity to
measure how closely a student's profile aligns with each topic in the
catalog.

## 2. Objectives Covered

| Objective              | How it was implemented |
|--------------------------|--------------------------|
| NLP Fundamentals          | Text is lowercased, stripped of punctuation, tokenized, stopwords removed, and lemmatized before vectorization. |
| Content-Based Filtering   | Student profiles and topic descriptions are matched purely on their own content (interests/skills vs. title/domain/tech stack) — no collaborative data needed. |
| TF-IDF Vectorization      | `TfidfVectorizer` converts cleaned text for both students and topics into comparable numeric vectors. |
| Cosine Similarity         | `cosine_similarity` measures the angle between a student's vector and each topic's vector to score relevance. |
| Topic Modeling            | Trend analysis summarizes domain/technology frequency across the catalog; KMeans clustering groups similar topics automatically. |
| Recommendation Generation | `recommend_for_student()` returns the top-N highest-scoring topics for a given student. |

## 3. System Architecture

```
Student Profile (interests + skills)      Topic Catalog (title + domain + tech stack)
            │                                            │
            ▼                                            ▼
      Text Preprocessing                          Text Preprocessing
            │                                            │
            ▼                                            ▼
       TF-IDF Vector  ─────────► Cosine Similarity ◄───── TF-IDF Vectors (all topics)
                                        │
                                        ▼
                            Ranked Top-N Recommendations
                                        │
                     ┌──────────────────┼──────────────────┐
                     ▼                  ▼                  ▼
           Difficulty Filter      Domain Filter     (separately) Trend Analysis
                                                        & Topic Clustering
```

## 4. Code Documentation

### `ProjectTopicRecommender` class

| Method                       | Purpose |
|-------------------------------|---------|
| `load_topics()`                | Builds the sample project topic database (10 topics with domain, tech stack, difficulty, duration). |
| `load_students()`              | Builds sample student profiles (interests, skills, experience level). |
| `preprocess_text(text)`        | Cleans and lemmatizes text for vectorization. |
| `create_topic_vectors()`       | Fits a TF-IDF vectorizer on all topic descriptions. |
| `recommend_for_student(id, n)` | Vectorizes a student's profile, scores it against all topics via cosine similarity, and returns the top N matches. |
| `filter_by_difficulty()`       | Filters a list of recommendations down to a chosen difficulty level. |
| `filter_by_domain()`           | Filters recommendations down to a chosen domain. |
| `get_topic_details(id)`        | Looks up full details for a specific topic ID. |
| `trend_analysis()`             | Aggregates domain counts, technology frequency, and difficulty breakdown across the whole catalog. |
| `cluster_topics(n_clusters)`   | Runs KMeans on the topic TF-IDF vectors to group similar topics together. |

### Example recommendation output

```
1. AI-Powered Chatbot for Mental Health Support
   Domain: Healthcare | Difficulty: Intermediate | Duration: 4 weeks
   Tech Stack: Python, NLP, Transformers, Flask
   Match Score: 61.2%
```

## 5. Testing

The system was tested by:

- **Single-student recommendation** — generated top-5 matches for Student S001 (interested in Healthcare/NLP/Chatbot); the top result was the healthcare chatbot topic, confirming the similarity scoring works as expected.
- **Difficulty filtering** — filtering S001's recommendations down to "Advanced" correctly returned only the Healthcare Diagnosis (Deep Learning) topic.
- **All-students pass** — ran recommendations for all 5 sample students and confirmed each received topics aligned with their stated interests (e.g., Bob → Finance/Prediction topics, Charlie → Automotive/Computer Vision topics).
- **Trend analysis** — verified domain and technology counts matched the underlying dataset (e.g., Python appears in all 10 topics).
- **Clustering** — ran KMeans with 3 clusters and confirmed topics with similar themes (e.g., NLP-heavy topics) grouped together.

## 6. Limitations & Future Improvements

- The topic and student datasets are small, hardcoded samples — a real system would pull from a live database.
- Content-based filtering only considers what's explicitly written in profiles/topics; it can't discover novel interests the way collaborative filtering can.
- No web interface yet — the bonus "Flask/Django" integration could expose this as an API or simple form-based UI.
- Clustering uses a fixed number of clusters; a real system might choose this automatically (e.g., via silhouette score).

## 7. Conclusion

This project demonstrates the core skills targeted by the internship task —
NLP preprocessing, TF-IDF vectorization, and cosine-similarity-based
content matching — combined into a working recommender with two additional
bonus features (trend analysis and topic clustering) layered on top of the
same vector representations.
