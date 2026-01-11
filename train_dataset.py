import pandas as pd
from preprocess import preprocess_text
from embedding_model import get_embeddings

DATASET = "data/data_job_posts.csv"
OUTPUT = "data/job_posts_processed.pkl"

df = pd.read_csv(DATASET)

df["clean_desc"] = df["JobDescription"].astype(str).apply(preprocess_text)

print("Cleaning complete.")
print(df["clean_desc"].head())

df["embedding"] = get_embeddings(df["clean_desc"].tolist()).tolist()

df.to_pickle(OUTPUT)

print("DONE. Saved processed dataset →", OUTPUT)
