# app.py
# Course Recommendation MVP (single-file Streamlit app)
# Run: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import matplotlib.pyplot as plt
import random

st.set_page_config(layout="wide", page_title="Course Recommender MVP")

# -------------------------
# 1) Course catalog (in-memory)
# -------------------------
def build_course_catalog():
    # skill_vec order: [python, math, ml, web, cloud]
    courses = [
        {"id": "C101", "title": "Python for Beginners",        "skill_vec":[1,0,0,0,0],    "duration":10, "cost":0,  "cert":"Certificate", "difficulty":1, "career":"Developer"},
        {"id": "C102", "title": "Statistics & Probability",    "skill_vec":[0,1,0,0,0],    "duration":20, "cost":10, "cert":"Certificate", "difficulty":2, "career":"Data Analyst"},
        {"id": "C103", "title": "Intro to Machine Learning",   "skill_vec":[0.8,0.6,1,0,0], "duration":40, "cost":50, "cert":"Professional","difficulty":3, "career":"Data Scientist"},
        {"id": "C104", "title": "Deep Learning Basics",        "skill_vec":[0.7,0.2,1,0,0], "duration":50, "cost":80, "cert":"Professional","difficulty":4, "career":"ML Engineer"},
        {"id": "C105", "title": "Web Development (HTML/CSS/JS)","skill_vec":[0.3,0,0,1,0],    "duration":30, "cost":20, "cert":"Certificate", "difficulty":2, "career":"Web Developer"},
        {"id": "C106", "title": "Cloud Fundamentals (AWS/GCP)", "skill_vec":[0,0,0,0,1],    "duration":25, "cost":40, "cert":"Certificate", "difficulty":2, "career":"Cloud Engineer"},
        {"id": "C107", "title": "MLOps & Deployment",          "skill_vec":[0.6,0.2,0.9,0,0.7],"duration":35,"cost":70,"cert":"Professional","difficulty":4,"career":"ML Engineer"},
        {"id": "C108", "title": "Data Visualization",          "skill_vec":[0.6,0.5,0.2,0,0], "duration":15, "cost":15, "cert":"Certificate", "difficulty":1, "career":"Data Analyst"}
    ]
    df = pd.DataFrame(courses)
    df["skill_vec"] = df["skill_vec"].apply(lambda x: np.array(x, dtype=float))
    return df

# -------------------------
# 2) Synthetic learners + clustering
# -------------------------
def generate_synthetic_learners(courses_df, n=300, random_seed=42):
    random.seed(random_seed)
    np.random.seed(random_seed)
    rows = []
    for i in range(n):
        math = np.clip(50 + np.random.randn()*15, 0, 100)
        prog = np.clip(50 + np.random.randn()*20, 0, 100)
        stats = np.clip(50 + np.random.randn()*15, 0, 100)
        interest_ai = int(np.random.binomial(1, 0.4))
        interest_web = int(np.random.binomial(1, 0.4))
        interest_cloud = int(np.random.binomial(1, 0.25))

        # simulate previously taken courses (maybe empty)
        course_choices = []
        for _ in range(np.random.choice([0,1,2,3], p=[0.2,0.4,0.3,0.1])):
            weights = []
            for vec in courses_df["skill_vec"]:
                w = (interest_ai * vec[2]) + (interest_web * vec[3]) + (interest_cloud * vec[4]) + 0.2*np.random.rand()
                weights.append(max(0.01, w))
            chosen = np.random.choice(courses_df["id"], p=np.array(weights)/np.sum(weights))
            course_choices.append(chosen)

        rows.append({
            "learner_id": f"L{i+1:03d}",
            "math": math, "prog": prog, "stats": stats,
            "interest_ai": interest_ai, "interest_web": interest_web, "interest_cloud": interest_cloud,
            "courses": course_choices
        })
    return pd.DataFrame(rows)

def train_cluster_model(learners_df, n_clusters=4):
    feats = learners_df[["math","prog","stats","interest_ai","interest_web","interest_cloud"]].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(feats)
    kmeans = KMeans(n_clusters=n_clusters, random_state=1, n_init=10)
    labels = kmeans.fit_predict(Xs)
    learners_df = learners_df.copy()
    learners_df["cluster"] = labels
    return learners_df, scaler, kmeans

# -------------------------
# 3) Recommendation logic
# -------------------------
def recommend_courses(student_vec_raw, courses_df, learners_df, scaler, kmeans,
                      allowed_certs=None, max_duration=None, max_cost=None):
    # student_vec_raw = [math, prog, stats, ai, web, cloud]
    Xs_student = scaler.transform([student_vec_raw])
    cluster_label = int(kmeans.predict(Xs_student)[0])

    # popularity inside cluster
    cluster_learners = learners_df[learners_df["cluster"]==cluster_label]
    course_counts = {}
    for cl in cluster_learners["courses"]:
        for c in cl:
            course_counts[c] = course_counts.get(c, 0) + 1
    max_count = max(course_counts.values()) if course_counts else 1

    # course skill arrays
    skill_arrs = np.stack(courses_df["skill_vec"].values)

    # build student skill vector in same 5-dim space
    # mapping: python ~ prog+math, math ~ math, ml ~ stats+prog, web~interest_web, cloud~interest_cloud
    student_skill_vec = np.array([
        0.6 * (student_vec_raw[1]/100.0) + 0.4 * (student_vec_raw[0]/100.0),   # python
        (student_vec_raw[0]/100.0),                                          # math
        0.6 * (student_vec_raw[2]/100.0) + 0.4 * (student_vec_raw[1]/100.0),  # ml
        student_vec_raw[4],                                                   # web (0/1)
        student_vec_raw[5]                                                    # cloud (0/1)
    ], dtype=float).reshape(1,-1)

    sims = cosine_similarity(skill_arrs, student_skill_vec).flatten()
    sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-9)

    pops = np.array([ course_counts.get(cid,0)/max_count for cid in courses_df["id"] ], dtype=float)
    final_score = 0.75 * sims + 0.25 * pops

    # filters
    mask = np.ones(len(courses_df), dtype=bool)
    if allowed_certs:
        mask = mask & courses_df["cert"].isin(allowed_certs)
    if max_duration is not None:
        mask = mask & (courses_df["duration"] <= max_duration)
    if max_cost is not None:
        mask = mask & (courses_df["cost"] <= max_cost)

    results = courses_df[mask].copy().reset_index(drop=True)
    # map arrays to filtered results
    results["similarity"] = sims[mask]
    results["popularity"] = pops[mask]
    results["score"] = final_score[mask]
    results = results.sort_values("score", ascending=False).reset_index(drop=True)
    return results, cluster_label, len(cluster_learners)

# -------------------------
# 4) Streamlit UI
# -------------------------
courses_df = build_course_catalog()
learners = generate_synthetic_learners(courses_df, n=300)
learners, scaler, kmeans = train_cluster_model(learners, n_clusters=4)

st.title("Course Recommendation — Minimal MVP")
st.markdown("Enter a student profile & filters (sidebar) and click **Recommend**.")

with st.sidebar:
    st.header("Student profile")
    name = st.text_input("Name", value="Student")
    math_score = st.slider("Math score (0-100)", 0, 100, 60)
    prog_score = st.slider("Programming score (0-100)", 0, 100, 60)
    stats_score = st.slider("Statistics score (0-100)", 0, 100, 55)
    interest_ai = st.checkbox("Interested in AI / ML", value=True)
    interest_web = st.checkbox("Interested in Web", value=False)
    interest_cloud = st.checkbox("Interested in Cloud", value=False)
    desired_career = st.selectbox("Target career", ["Data Analyst", "Data Scientist", "ML Engineer", "Web Developer", "Cloud Engineer", "Developer"])

    st.markdown("---")
    st.header("Filters")
    cert_options = courses_df["cert"].unique().tolist()
    choose_certs = st.multiselect("Certification types (leave blank = any)", cert_options, default=[])
    max_dur = st.slider("Max duration (hours)", 5, 100, 60)
    max_cost = st.slider("Max cost (USD)", 0, 200, 100)

    st.markdown("---")
    run_rec = st.button("Recommend")

if run_rec:
    student_vec = [math_score, prog_score, stats_score, 1 if interest_ai else 0, 1 if interest_web else 0, 1 if interest_cloud else 0]
    allowed = choose_certs if len(choose_certs)>0 else None
    recs, cluster_label, peers_count = recommend_courses(student_vec, courses_df, learners, scaler, kmeans,
                                                        allowed_certs=allowed, max_duration=max_dur, max_cost=max_cost)
    st.success(f"Found {len(recs)} matching courses — showing top recommendations.")
    st.write(f"Assigned cluster: **{cluster_label}** — peers in cluster: **{peers_count}**")

    table_cols = ["id","title","career","duration","cost","cert","similarity","popularity","score"]
    st.dataframe(recs[table_cols].round({"similarity":3,"popularity":3,"score":3}))

    st.markdown("### Explainability / Why these?")
    for _, row in recs.head(6).iterrows():
        match_scores = (row["skill_vec"] * np.array([prog_score/100.0, math_score/100.0, stats_score/100.0, 1 if interest_web else 0, 1 if interest_cloud else 0]))
        top_idx = np.argsort(-match_scores)[:3]
        skill_names = ["python","math","ml","web","cloud"]
        reason = ", ".join([f"{skill_names[i]} ({match_scores[i]:.2f})" for i in top_idx if match_scores[i]>0.01])
        st.markdown(f"**{row['id']} — {row['title']}** — score: {row['score']:.3f}  \n Reasons: {reason}  \n Certification: {row['cert']}, Duration: {row['duration']}h, Cost: ${row['cost']}")

    # Career path graph (simple directed path of top recommendations)
    chosen = recs.head(4).copy()
    if len(chosen) > 1:
        chosen = chosen.sort_values(["difficulty","duration"])
        G = nx.DiGraph()
        nodes = chosen["id"].tolist()
        for n in nodes:
            title = chosen[chosen["id"]==n]["title"].values[0]
            G.add_node(n, label=title)
        for a,b in zip(nodes, nodes[1:]):
            G.add_edge(a,b)
        plt.figure(figsize=(8,3))
        pos = nx.spring_layout(G, seed=2)
        nx.draw(G, pos, with_labels=True, node_size=1600, font_size=9)
        labels = nx.get_node_attributes(G,'label')
        for n,p in pos.items():
            plt.text(p[0], p[1]-0.08, labels[n], horizontalalignment='center', fontsize=8)
        st.pyplot(plt)
        plt.clf()
    else:
        st.info("Get at least 2 recommended courses to show a simple career path.")

    # Peer benchmarking (simple counts)
    st.markdown("### Peer benchmarking (cluster snapshot)")
    top_courses = {}
    cl_learners = learners[learners["cluster"]==cluster_label]
    for c in cl_learners["courses"]:
        for cc in c:
            top_courses[cc] = top_courses.get(cc,0)+1
    if top_courses:
        top_sorted = sorted(top_courses.items(), key=lambda x:-x[1])[:5]
        st.write("Top courses taken by peers in your cluster (course id : count):")
        st.write(top_sorted)
    else:
        st.write("Peers haven't taken many tracked courses (synthetic data).")

else:
    st.info("Fill profile & filters then click **Recommend**.")
