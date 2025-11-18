import pandas as pd
import numpy as np
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import faiss
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

##### BUILDING EMBEDS/INDEXs
#embedder = SentenceTransformer("all-MiniLM-L6-v2")
# df = pd.read_csv("2022-2024_crime.csv").dropna()
# def row_to_text(row):
#     return (
#         f"Area: {row['Area']} sqm, Beds: {row['Beds']}, Baths: {row['Baths']}, "
#         f"Parking: {row['Parking']}, Type: {row['Property Type']}, Suburb: {row['Suburb']}, "
#         f"LGA: {row['LGA']}, Month: {row['Month']}, Year: {row['Year']}, "
#         f"Crime Rate: {row['Crime Rate Percentage']}, Price: {row['Price/Rent']}"
#     )
# df["text"] = df.apply(row_to_text, axis=1)
# embeddings = embedder.encode(df["text"].tolist(), convert_to_numpy=True)
# index = faiss.IndexFlatL2(embeddings.shape[1])
# index.add(embeddings)
# Save after building FAISS index
# np.save("faiss_embeddings_2015-2019.npy", embeddings)
# df.to_csv("retrieval_texts_2015-2019.csv", index=False)
# faiss.write_index(index, "faiss_index_2015-2019.idx")

#Load embeddings, text corpus, and index
embeddings = np.load("faiss_embeddings_2022-2024.npy")
df = pd.read_csv("retrieval_texts_2022-2024.csv")
index = faiss.read_index("faiss_index_2022-2024.idx")

df = df.dropna(subset=["Area", "Beds", "Baths", "Parking", "Property Type", "Suburb", "LGA", "Month", "Year", "Crime Rate Percentage", "Price/Rent"])
test_df = df.sample(n=50, random_state=42)

model_name = "t5_base-price-predictor_2022-2024"
### Change up the trained models here, im just messing around with diff param models
#model_name = "flan_t5_price_predictor"
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = T5Tokenizer.from_pretrained(f"./{model_name}")
model = T5ForConditionalGeneration.from_pretrained(f"./{model_name}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

#Prediction loop
results = []
y_true, y_pred = [], []

for idx, row in test_df.iterrows():
    query_text = (
        f"Area: {row['Area']} sqm, Beds: {row['Beds']}, Baths: {row['Baths']}, "
        f"Parking: {row['Parking']}, Type: {row['Property Type']}, Suburb: {row['Suburb']}, "
        f"LGA: {row['LGA']}, Month: {row['Month']}, Year: {row['Year']}, "
        f"Crime Rate: {row['Crime Rate Percentage']}"
    )

    query_vector = embedder.encode([query_text])
    D, I = index.search(np.array(query_vector), k=3)
    retrieved_examples = "\n".join(df["text"].iloc[i] for i in I[0])

    prompt = (
        f"Use the following examples to estimate price:\n{retrieved_examples}\n\n"
        f"Now predict the price for:\n{query_text}"
    )

    input_ids = tokenizer.encode(prompt, return_tensors="pt", max_length=512, truncation=True).to(device)
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_new_tokens=16)
    prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    match = re.search(r"\d[\d,\.]*", prediction)
    if match:
        pred = float(match.group(0).replace(",", ""))
    else:
        pred = 0.0

    actual = float(row["Price/Rent"])
    error = abs(pred - actual)

    y_true.append(actual)
    y_pred.append(pred)

    results.append({
        "model": model_name,
        "error": error,
        "actual": actual,
        "predicted": pred
    })

    print(f"[{len(y_pred)}/50] Actual: {actual} | Predicted: {pred}")

#Evaluation metrics
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)
mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true))) * 100

print(f"\nMAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²:   {r2:.4f}")
print(f"MAPE: {mape:.2f}%")