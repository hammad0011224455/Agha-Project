import pandas as pd
from similarity_ranker import compute_similarity_scores

df = pd.read_pickle("data/job_posts_processed.pkl")

job_text = df["clean_desc"].iloc[0]

resume = ["uploads/resumes/sample_resume.txt"]

print(compute_similarity_scores(job_text, resume))
