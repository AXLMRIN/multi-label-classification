import pandas as pd 
import numpy as np

import pandas as pd

df = pd.concat((
    pd.read_csv("../_data-HF/raw/train.csv"),
    pd.read_csv("../_data-HF/raw/test.csv")
))

df.loc[:,"n_labels"] = (
    df[[col for col in df.columns if col.startswith("Label")]]
    .notna()
    .sum(axis = 1)
)

def preprocess(row:dict):
    out = {
        "label1": row["Label 1"],
        "label2": row["Label 2"],
        "label3": row["Label 3"],
        "label4": row["Label 4"],
        "label5": row["Label 5"],
        "n_label": row["n_labels"]
    }
    out["text"] = f"Title: {row['Title']}\n\nSummary: {row['Content']}"
    return pd.Series(out)
    
df_preprocessed = df.apply(preprocess, axis=1)

df_preprocessed = df_preprocessed.fillna(0)
df_preprocessed.loc[:, "label1"] = df_preprocessed["label1"].replace({"other":0})
df.astype(str)

def binarise(element):
    if element == "0" or element == 0:
        return 0
    else: 
        return 1

cols = ["label1", "label2", "label3", "label4", "label5"]
for col in cols:
    df_preprocessed.loc[:, "B" + col] = df_preprocessed[col].apply(binarise)

df_preprocessed.loc[:, "n_label_check"] = (
    df_preprocessed["Blabel1"] + 
    df_preprocessed["Blabel2"] + 
    df_preprocessed["Blabel3"] + 
    df_preprocessed["Blabel4"] + 
    df_preprocessed["Blabel5"]
)

(
    df_preprocessed[["text"] + ["Blabel"+str(i) for i in range(1, 6)]]
    .to_csv("../_data-HF/checkpoints/all.csv", index = False)
)

# ----
from datasets import Dataset

df = pd.read_csv("../_data-HF/checkpoints/all.csv")

ds = Dataset.from_dict({
    "id": [i for i in range(len(df))], 
    "text": df["text"].to_list(),
    "Blabel1": df["Blabel1"].to_list(),
    "Blabel2": df["Blabel2"].to_list(),
    "Blabel3": df["Blabel3"].to_list(),
    "Blabel4": df["Blabel4"].to_list(),
    "Blabel5": df["Blabel5"].to_list()
})

ds.save_to_disk("../_data-HF/checkpoints/ds_clean")