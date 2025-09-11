import os
import requests
import zipfile
import logging
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ========================
# CONFIG
# ========================
HF_MODEL_URL = "https://huggingface.co/Huy1166/model1/resolve/main/movie_embedding_model.zip"
MODEL_DIR = "movie_embedding_model"
MOVIE_FILE = "movies2.csv"  # file dữ liệu phim (nếu cần)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")  # Đặt token trong Render -> Environment Variables

# ========================
# DOWNLOAD & LOAD MODEL
# ========================
def download_and_load_model():
    if not os.path.exists(MODEL_DIR):
        print("🔽 Đang tải model từ Hugging Face...")
        r = requests.get(HF_MODEL_URL)
        with open("model.zip", "wb") as f:
            f.write(r.content)

        with zipfile.ZipFile("model.zip", "r") as zip_ref:
            zip_ref.extractall(MODEL_DIR)
        print("✅ Model đã được giải nén vào:", MODEL_DIR)

    model = SentenceTransformer(MODEL_DIR)
    print("🚀 Model đã load thành công!")
    return model

model = download_and_load_model()

# ========================
# LOAD MOVIE DATA
# ========================
if os.path.exists(MOVIE_FILE):
    df = pd.read_csv(MOVIE_FILE, on_bad_lines="skip")
    if "tenphim" not in df.columns or "noidung" not in df.columns:
        df.columns = ["tenphim", "noidung"]
    df.dropna(subset=["noidung"], inplace=True)

    print("🔄 Đang tạo embeddings cho dữ liệu phim...")
    movie_embeddings = model.encode(df["noidung"].tolist(), convert_to_numpy=True)
    df["embedding"] = movie_embeddings.tolist()
else:
    print("⚠️ Không tìm thấy file movies2.csv, bot chỉ trả về phản hồi mẫu.")
    df = None

# ========================
# SEARCH FUNCTION
# ========================
def find_similar_movies(user_query, top_k=5):
    if df is None:
        return [{"tenphim": "Không có dữ liệu", "do_tuong_tu": 0, "noidung_goc": "⚠️ Bạn chưa tải movies.csv"}]

    query_embedding = model.encode(user_query)
    similarities = cosine_similarity(query_embedding.reshape(1, -1), np.array(df["embedding"].tolist()))[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = []
    for i in top_indices:
        results.append({
            "tenphim": df.iloc[i]["tenphim"],
            "do_tuong_tu": similarities[i],
            "noidung_goc": df.iloc[i]["noidung"]
        })
    return results

# ========================
# TELEGRAM BOT HANDLERS
# ========================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🎬 Xin chào! Hãy nhập nội dung phim để tôi gợi ý phim tương tự.")

async def recommend(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_input = update.message.text
    results = find_similar_movies(user_input)

    reply = "🎥 Các phim gợi ý:\n"
    for movie in results:
        reply += f"- {movie['tenphim']} (Độ tương tự: {movie['do_tuong_tu']:.2f})\n"
    await update.message.reply_text(reply)

# ========================
# MAIN
# ========================
def main():
    logging.basicConfig(level=logging.INFO)

    if TELEGRAM_TOKEN is None:
        raise ValueError("❌ Thiếu TELEGRAM_TOKEN trong biến môi trường!")

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, recommend))

    print("🤖 Bot đã sẵn sàng chạy...")
    app.run_polling()

if __name__ == "__main__":
    main()
