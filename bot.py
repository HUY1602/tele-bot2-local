import os
import logging
import pandas as pd
import numpy as np
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ========================
# CONFIG
# ========================
MODEL_DIR = "movie_embedding_model"   # thư mục model đã giải nén sẵn trên máy
MOVIE_FILE = "movies2.csv"            # file dữ liệu phim (local)
TELEGRAM_TOKEN = "8251305407:AAHUDVzmovf2bCVXEJfaODMZmLz4vge1kwE"  # thay token thật của bạn vào đây

# ========================
# LOAD MODEL
# ========================
def load_model():
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(f"❌ Không tìm thấy model trong {MODEL_DIR}, hãy chắc chắn đã giải nén tại đây!")

    model = SentenceTransformer(MODEL_DIR)
    print("🚀 Model đã load thành công từ local!")
    return model

model = load_model()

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
    print(f"⚠️ Không tìm thấy file {MOVIE_FILE}, bot sẽ trả về phản hồi mẫu.")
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

    if TELEGRAM_TOKEN is None or TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        raise ValueError("❌ Bạn chưa nhập TELEGRAM_TOKEN!")

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, recommend))

    print("🤖 Bot đã sẵn sàng chạy local...")
    app.run_polling()

if __name__ == "__main__":
    main()
