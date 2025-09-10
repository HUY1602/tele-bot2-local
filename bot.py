import os
import zipfile
import requests
from sentence_transformers import SentenceTransformer, util
import pandas as pd
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# ========== Tải và giải nén model từ Hugging Face ==========
MODEL_URL = "https://huggingface.co/Huy1166/model1/resolve/main/movie_embedding_model.zip"
MODEL_DIR = "movie_embedding_model"

if not os.path.exists(MODEL_DIR):
    print("🔽 Downloading model from Hugging Face...")
    r = requests.get(MODEL_URL)
    with open("model.zip", "wb") as f:
        f.write(r.content)

    with zipfile.ZipFile("model.zip", "r") as zip_ref:
        zip_ref.extractall(MODEL_DIR)
    print("✅ Model downloaded and extracted!")

# Load model
model = SentenceTransformer(MODEL_DIR)

# ========== Load movie dataset ==========
# Bạn có thể để 1 file movies.csv trong repo GitHub
movies = pd.read_csv("movies2.csv")
movies["embedding"] = movies["content"].apply(lambda x: model.encode(x, convert_to_tensor=True))

# ========== Telegram Bot ==========
TOKEN = os.getenv("TELEGRAM_TOKEN")  # lấy từ biến môi trường trên Render

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🎬 Xin chào! Hãy nhập nội dung phim bạn thích.")

async def search_movie(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.message.text
    query_emb = model.encode(query, convert_to_tensor=True)

    # Tính độ tương đồng
    scores = [util.cos_sim(query_emb, emb).item() for emb in movies["embedding"]]
    movies["score"] = scores
    top_movies = movies.sort_values("score", ascending=False).head(3)

    response = "🎥 Các phim tương tự:\n"
    for _, row in top_movies.iterrows():
        response += f"- {row['title']} (similarity: {row['score']:.4f})\n"

    await update.message.reply_text(response)

def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, search_movie))

    print("🚀 Bot is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
