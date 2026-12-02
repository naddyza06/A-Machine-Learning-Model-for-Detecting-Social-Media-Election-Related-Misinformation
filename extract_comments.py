import pandas as pd
from pathlib import Path


raw = pd.read_csv("data/raw_records_all_v2.csv", dtype=str, keep_default_na=False)
comments = raw[raw["record_type"].isin(["comment", "reply"])].copy()
comments = comments[comments["original_text"].str.strip().ne("")]
comments = comments.drop_duplicates(subset="record_id")
Path("data/review").mkdir(parents=True, exist_ok=True)
comments.to_csv("data/review/youtube_comments_for_screening.csv",
                index=False, encoding="utf-8-sig")
print("Comments and replies:", len(comments))
