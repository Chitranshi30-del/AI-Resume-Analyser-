
import streamlit as st
import pandas as pd
import re
import fitz
import io
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import plotly.express as px

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

SKILLS = [
    "python", "java", "c++", "sql", "machine learning",
    "deep learning", "nlp", "natural language processing",
    "pandas", "numpy", "tensorflow", "pytorch",
    "scikit-learn", "statistics", "data analysis",
    "data visualization", "excel", "power bi", "tableau",
    "html", "css", "javascript", "react", "node.js",
    "git", "flask", "django", "computer vision",
    "docker", "aws"
]

def extract_resume_text(file):

    data = file.getvalue()
    name = file.name.lower()

    if name.endswith(".pdf"):
        doc = fitz.open(stream=data, filetype="pdf")
        return "\n".join(page.get_text() for page in doc)

    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)

    return ""

def clean_text(text):

    text = text.lower()
    text = re.sub(r'[^a-z0-9+#.\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def extract_skills(text):

    text = clean_text(text)
    found = []

    for skill in SKILLS:

        pattern = (
            r'(?<![a-z0-9])'
            + re.escape(skill)
            + r'(?![a-z0-9])'
        )

        if re.search(pattern, text):
            found.append(skill)

    return sorted(set(found))

st.title("📄 AI Resume Analyzer & Job Matching System")

st.write(
    "Upload your resume to analyze skills, "
    "discover job matches and identify skill gaps."
)

st.sidebar.title("Navigation")
st.sidebar.info(
    "Upload Resume → Analyze Skills → "
    "Find Jobs → Check Skill Gaps"
)

file = st.file_uploader(
    "Upload your Resume",
    type=["pdf", "docx"]
)

job_path = "dataset/jobs.csv"

if file is not None:

    try:

        resume_text = extract_resume_text(file)

        if len(resume_text.strip()) < 40:

            st.warning(
                "Not enough text extracted. "
                "Please upload a text-based resume."
            )

        else:

            jobs = pd.read_csv(job_path)

            resume_skills = extract_skills(resume_text)

            job_skills = [
                extract_skills(description)
                for description in jobs["job_description"]
            ]

            resume_clean = clean_text(resume_text)

            job_clean = [
                clean_text(description)
                for description in jobs["job_description"]
            ]

            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )

            vectors = vectorizer.fit_transform(
                [resume_clean] + job_clean
            )

            similarities = cosine_similarity(
                vectors[0:1],
                vectors[1:]
            )[0] * 100

            results = []

            for i, job in jobs.iterrows():

                required = set(job_skills[i])
                candidate = set(resume_skills)

                matched = sorted(candidate & required)
                missing = sorted(required - candidate)

                skill_score = (
                    len(matched) / len(required) * 100
                    if required else 0
                )

                text_score = similarities[i]

                final_score = (
                    0.65 * skill_score
                    + 0.35 * text_score
                )

                results.append({
                    "Job Title": job["job_title"],
                    "Skill Score": round(skill_score, 2),
                    "Text Similarity": round(text_score, 2),
                    "Match Score": round(final_score, 2),
                    "Matched Skills": matched,
                    "Missing Skills": missing
                })

            result_df = pd.DataFrame(results)

            result_df = result_df.sort_values(
                "Match Score",
                ascending=False
            ).reset_index(drop=True)

            st.success("Resume analyzed successfully!")

            st.header("Your Resume Analysis")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Skills Detected",
                    len(resume_skills)
                )

            with col2:
                st.metric(
                    "Jobs Analyzed",
                    len(jobs)
                )

            st.subheader("Extracted Skills")

            if resume_skills:
                st.write(", ".join(resume_skills))
            else:
                st.warning("No known skills detected.")

            st.divider()

            st.header("Top Job Recommendations")

            st.dataframe(
                result_df[
                    ["Job Title", "Skill Score",
                     "Text Similarity", "Match Score"]
                ].head(5),
                use_container_width=True,
                hide_index=True
            )

            chart = px.bar(
                result_df.head(5),
                x="Match Score",
                y="Job Title",
                orientation="h",
                title="Top 5 Job Matches",
                range_x=[0, 100]
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            st.divider()

            st.header("Skill Gap Analysis")

            selected_job = st.selectbox(
                "Select a job role",
                result_df["Job Title"].tolist()
            )

            selected = result_df[
                result_df["Job Title"] == selected_job
            ].iloc[0]

            st.metric(
                "Overall Job Match",
                f'{selected["Match Score"]}%'
            )

            st.write(
                "**Matched Skills:**",
                ", ".join(selected["Matched Skills"]) or "None"
            )

            st.write(
                "**Missing Skills:**",
                ", ".join(selected["Missing Skills"]) or "None"
            )

            st.info(
                "Match scores are estimates based on "
                "text similarity and detected skills. "
                "They are not hiring probabilities."
            )

    except Exception as e:

        st.error(f"Analysis error: {e}")

else:

    st.info("Please upload your resume to begin analysis.")

    st.subheader("Available Job Categories")

    jobs = pd.read_csv(job_path)

    st.dataframe(
        jobs[["job_title"]],
        use_container_width=True,
        hide_index=True
    )
