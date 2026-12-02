(function () {
  "use strict";

  /* ---------- Project topic catalogue (sample topics: replace with your own) ---------- */

  const TOPICS = [
    {
      title: "Student Course Registration Chatbot",
      summary: "A chatbot that answers registration questions and checks course eligibility based on a student's completed courses.",
      skills: ["Python", "NLP", "Chatbot design", "Rule-based logic"],
      level: "Intermediate",
      careers: ["software", "ml"],
      keywords: "chatbot students registration courses eligibility rules language questions help"
    },
    {
      title: "Resume Screening with NLP",
      summary: "A tool that reads resumes and ranks them against a job description using text processing and similarity scores.",
      skills: ["Python", "NLP", "TF-IDF", "scikit-learn"],
      level: "Intermediate",
      careers: ["ml", "data"],
      keywords: "resume job text nlp classification ranking matching similarity documents"
    },
    {
      title: "Internship Recommendation System",
      summary: "A recommender that matches student profiles with internships based on skills, interests, and location.",
      skills: ["Python", "pandas", "Recommender systems", "Data cleaning"],
      level: "Intermediate",
      careers: ["data", "ml"],
      keywords: "internship recommendation recommender students profile skills interests matching data"
    },
    {
      title: "Student Performance Predictor",
      summary: "A model that predicts student grades from attendance, study hours, and past scores, with an explanation of key factors.",
      skills: ["Python", "pandas", "Classification", "Model evaluation"],
      level: "Beginner",
      careers: ["data", "ml"],
      keywords: "student performance grades prediction model attendance study data classification education"
    },
    {
      title: "Sentiment Analysis of Student Feedback",
      summary: "A pipeline that classifies course feedback as positive, neutral, or negative and summarizes common themes.",
      skills: ["Python", "NLP", "Text classification", "Data visualization"],
      level: "Beginner",
      careers: ["data", "ml"],
      keywords: "sentiment feedback reviews text nlp classification positive negative themes opinions"
    },
    {
      title: "Movie Recommendation Engine",
      summary: "A recommender that suggests movies using ratings, genres, and similarity between users or titles.",
      skills: ["Python", "Collaborative filtering", "pandas", "Similarity metrics"],
      level: "Intermediate",
      careers: ["data", "ml"],
      keywords: "movie movies recommendation recommender ratings genres similarity users entertainment"
    },
    {
      title: "Personal Expense Tracker Dashboard",
      summary: "An app to log expenses and show spending patterns through charts and monthly summaries.",
      skills: ["JavaScript", "Data visualization", "Charts", "Local storage"],
      level: "Beginner",
      careers: ["web", "data", "product"],
      keywords: "expense money budget spending dashboard charts finance tracker visualization personal"
    },
    {
      title: "Fake News Detector",
      summary: "A classifier that labels news articles as likely real or fake using text features and a trained model.",
      skills: ["Python", "NLP", "Classification", "Feature engineering"],
      level: "Intermediate",
      careers: ["ml", "data"],
      keywords: "fake news articles text classification detection truth media language model"
    },
    {
      title: "Personal Portfolio Website Builder",
      summary: "A site generator where users fill in a form about themselves and get a ready-to-host portfolio page.",
      skills: ["HTML", "CSS", "JavaScript", "UI design"],
      level: "Beginner",
      careers: ["web", "design"],
      keywords: "portfolio website builder html css javascript design pages personal form layout"
    },
    {
      title: "Task Management App with Reminders",
      summary: "A web app for tasks and deadlines with priorities, filters, and browser notifications.",
      skills: ["JavaScript", "UI design", "State management", "Browser APIs"],
      level: "Beginner",
      careers: ["web", "software", "product"],
      keywords: "task tasks todo deadlines reminders productivity app priorities filters schedule"
    },
    {
      title: "Phishing Email Detector",
      summary: "A classifier that flags suspicious emails using features such as links, urgent wording, and sender details.",
      skills: ["Python", "Classification", "Feature engineering", "Security basics"],
      level: "Intermediate",
      careers: ["cyber", "ml"],
      keywords: "phishing email security threat detection links sender spam malicious classification"
    },
    {
      title: "Smart Attendance System",
      summary: "An attendance tool that recognizes students from a webcam feed and logs attendance automatically.",
      skills: ["Python", "OpenCV", "Computer vision", "Database basics"],
      level: "Advanced",
      careers: ["ml", "software"],
      keywords: "attendance face recognition camera vision images students detection automatic"
    },
    {
      title: "Cloud-Hosted Notes App",
      summary: "A notes app with user login, saved notes in a cloud database, and an API connecting front end and back end.",
      skills: ["JavaScript", "REST APIs", "Databases", "Cloud deployment"],
      level: "Advanced",
      careers: ["cloud", "software", "web"],
      keywords: "notes cloud database api login authentication backend deployment server storage"
    },
    {
      title: "Sales Forecasting Dashboard",
      summary: "A dashboard that forecasts monthly sales from past data and highlights trends and seasonality.",
      skills: ["Python", "Time series", "Forecasting", "Data visualization"],
      level: "Intermediate",
      careers: ["data", "product"],
      keywords: "sales forecasting dashboard time series trends seasonality business data prediction charts"
    },
    {
      title: "Usability Study of a Campus App",
      summary: "A research project that interviews students, tests an app's flow, and proposes a redesigned prototype.",
      skills: ["User research", "Usability testing", "Figma", "Prototyping"],
      level: "Beginner",
      careers: ["design", "product"],
      keywords: "usability user research interviews prototype figma design campus app testing experience"
    }
  ];

  // Extra words added to the query for each career goal, so the goal itself affects matching.
  const GOAL_WORDS = {
    data: "data analysis statistics insights",
    ml: "machine learning model prediction ai",
    software: "software programming development application",
    web: "web development frontend javascript website",
    cyber: "security cybersecurity threat protection",
    cloud: "cloud devops deployment infrastructure server",
    design: "design user experience research interface",
    product: "product users metrics strategy"
  };

  const STOP_WORDS = new Set([
    "the", "and", "for", "with", "a", "an", "of", "to", "in", "on", "is", "are", "be", "or",
    "as", "at", "by", "from", "that", "this", "it", "we", "you", "your", "our", "will", "can",
    "using", "use", "have", "has", "etc", "who", "what", "how", "about", "into", "their", "they",
    "e", "g", "eg", "i", "me", "my", "like", "love", "enjoy", "interested", "want", "good"
  ]);

  /* ---------- ENGINE: text processing, TF-IDF, cosine similarity ---------- */

  // Remembers a readable form for each stem, so chips show "panda" not "pandas".
  const displayForm = {};

  function tokenize(text) {
    const words = (text || "").toLowerCase().match(/[a-z][a-z0-9+#]+/g) || [];
    return words
      .filter(function (w) { return !STOP_WORDS.has(w); })
      .map(function (w) {
        // Simple plural handling so "chatbots" matches "chatbot" and "students" matches "student".
        const stem = (w.length > 4 && w.endsWith("s") && !w.endsWith("ss")) ? w.slice(0, -1) : w;
        if (!displayForm[stem]) displayForm[stem] = w;
        return stem;
      });
  }

  function readable(stem) {
    return displayForm[stem] || stem;
  }

  // Builds TF-IDF vectors for all documents in one shared vocabulary.
  function tfidfVectors(docs) {
    const tokenized = docs.map(tokenize);
    const total = docs.length;
    const docFreq = {};
    tokenized.forEach(function (tokens) {
      new Set(tokens).forEach(function (t) { docFreq[t] = (docFreq[t] || 0) + 1; });
    });
    return tokenized.map(function (tokens) {
      const counts = {};
      tokens.forEach(function (t) { counts[t] = (counts[t] || 0) + 1; });
      const length = tokens.length || 1;
      const vector = {};
      Object.keys(counts).forEach(function (t) {
        const tf = counts[t] / length;
        const idf = Math.log((1 + total) / (1 + docFreq[t])) + 1;
        vector[t] = tf * idf;
      });
      return vector;
    });
  }

  function cosineSimilarity(a, b) {
    let dot = 0, normA = 0, normB = 0;
    Object.keys(a).forEach(function (k) {
      normA += a[k] * a[k];
      if (b[k]) dot += a[k] * b[k];
    });
    Object.keys(b).forEach(function (k) { normB += b[k] * b[k]; });
    if (!normA || !normB) return 0;
    return dot / Math.sqrt(normA * normB);
  }

  function recommend(input) {
    const goalWords = input.goal ? GOAL_WORDS[input.goal] : "";
    const query = [input.interests, input.skills, goalWords].join(" ");
    const queryWords = new Set(tokenize(query));

    if (queryWords.size === 0 && !input.goal) {
      return { error: "Please enter at least one interest or skill, or choose a career goal." };
    }

    const pool = TOPICS.filter(function (t) {
      return input.level === "any" || !input.level || t.level === input.level;
    });
    if (pool.length === 0) {
      return { error: "No topics match this difficulty. Try 'Any level'." };
    }

    const docs = pool.map(function (t) { return t.title + " " + t.summary + " " + t.keywords + " " + t.skills.join(" "); });
    docs.push(query);
    const vectors = tfidfVectors(docs);
    const queryVector = vectors[vectors.length - 1];

    const results = pool.map(function (topic, i) {
      const similarity = cosineSimilarity(queryVector, vectors[i]);
      const careerMatch = Boolean(input.goal) && topic.careers.indexOf(input.goal) !== -1;
      const score = Math.min(100, Math.round(similarity * 85 + (careerMatch ? 15 : 0)));

      const topicWords = new Set(tokenize(docs[i]));
      const matched = Array.from(queryWords).filter(function (w) { return topicWords.has(w); });

      return { topic: topic, score: score, matched: matched.slice(0, 6), careerMatch: careerMatch };
    });

    const ranked = results
      .filter(function (r) { return r.score >= 5; })
      .sort(function (a, b) { return b.score - a.score; })
      .slice(0, 5);

    if (ranked.length === 0) {
      return { error: "No close matches found. Try adding more specific interests or skills." };
    }
    return { results: ranked };
  }

  /* ---------- UI ---------- */

  const form = document.getElementById("topic-form");
  const errorEl = document.getElementById("form-error");
  const resultsSection = document.getElementById("results");
  const resultList = document.getElementById("result-list");
  const againBtn = document.getElementById("again-btn");

  function makeChip(text, className) {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = text;
    return span;
  }

  function renderResults(ranked) {
    resultList.innerHTML = "";

    ranked.forEach(function (r) {
      const card = document.createElement("article");
      card.className = "topic-card";

      const top = document.createElement("div");
      top.className = "topic-top";
      const title = document.createElement("div");
      title.className = "topic-title";
      title.textContent = r.topic.title;
      const score = document.createElement("span");
      score.className = "topic-score";
      score.textContent = r.score + "% match";
      top.appendChild(title);
      top.appendChild(score);

      const summary = document.createElement("p");
      summary.className = "topic-summary";
      summary.textContent = r.topic.summary;

      const meta = document.createElement("div");
      meta.className = "topic-meta";
      meta.innerHTML = "";
      const level = document.createElement("strong");
      level.textContent = "Level: ";
      meta.appendChild(level);
      meta.appendChild(document.createTextNode(r.topic.level));

      const skillsLabel = document.createElement("div");
      skillsLabel.className = "topic-meta";
      const sl = document.createElement("strong");
      sl.textContent = "Skills you'll build: ";
      skillsLabel.appendChild(sl);
      skillsLabel.appendChild(document.createTextNode(r.topic.skills.join(", ")));

      const chips = document.createElement("div");
      chips.className = "chips";
      if (r.careerMatch) chips.appendChild(makeChip("Fits your career goal", "chip match"));
      r.matched.forEach(function (w) { chips.appendChild(makeChip(readable(w), "chip")); });

      card.appendChild(top);
      card.appendChild(summary);
      card.appendChild(meta);
      card.appendChild(skillsLabel);
      if (chips.childNodes.length) card.appendChild(chips);

      resultList.appendChild(card);
    });
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    errorEl.textContent = "";

    const input = {
      interests: document.getElementById("interests").value.trim(),
      skills: document.getElementById("skills").value.trim(),
      goal: document.getElementById("goal").value,
      level: document.getElementById("level").value
    };

    const outcome = recommend(input);
    if (outcome.error) {
      errorEl.textContent = outcome.error;
      resultsSection.hidden = true;
      return;
    }

    renderResults(outcome.results);
    form.closest(".panel").hidden = true;
    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  againBtn.addEventListener("click", function () {
    resultsSection.hidden = true;
    form.closest(".panel").hidden = false;
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
})();
