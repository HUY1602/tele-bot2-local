import os
import requests
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from telegram.ext import Application, MessageHandler, filters

# ==============================
# Cấu hình Hugging Face API
# ==============================
HF_API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/HUY1166/model1"
HF_HEADERS = {"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"}

# ==============================
# Hàm gọi Hugging Face để lấy embedding
# ==============================
def get_embedding(text: str):
    response = requests.post(HF_API_URL, headers=HF_HEADERS, json={"inputs": text})
    if response.status_code != 200:
        print("Lỗi HF API:", response.text)
        return None
    return response.json()[0]  # Trả về vector 1 chiều

# ==============================
# Load dữ liệu phim
# ==============================
df = pd.read_csv("movies2.csv")

# Tạo embedding cho tất cả phim (chỉ chạy 1 lần khi khởi động bot)
print("🔎 Đang tạo embedding cho dữ liệu phim...")
movie_embeddings = []
for desc in df["noidung"].tolist():
    emb = get_embedding(desc)
    movie_embeddings.append(emb)
df["embedding"] = movie_embeddings
print("✅ Hoàn tất tạo embedding!")

# ==============================
# Hàm tìm phim tương tự
# ==============================
def find_similar_movies(user_query, top_k=5):
    query_emb = np.array(get_embedding(user_query)).reshape(1, -1)
    movie_embs = np.array(df["embedding"].tolist())
    
    sims = cosine_similarity(query_emb, movie_embs)[0]
    top_idx = np.argsort(sims)[-top_k:][::-1]
    
    results = []
    for i in top_idx:
        results.append({
            "tenphim": df.iloc[i]["tenphim"],
            "noidung": df.iloc[i]["noidung"],
            "do_tuong_tu": sims[i]
        })
    return results

# ==============================
# Xử lý tin nhắn từ user
# ==============================
async def handle_message(update, context):
    user_text = update.message.text
    await update.message.reply_text("⏳ Đang tìm phim tương tự...")

    results = find_similar_movies(user_text, top_k=5)

    reply = "🎬 Các phim gần với mô tả của bạn:\n\n"
    for r in results:
        reply += f"- {r['tenphim']} (Độ tương tự: {r['do_tuong_tu']:.4f})\n"
        reply += f"  📖 {r['noidung'][:120]}...\n\n"

    await update.message.reply_text(reply)

# ==============================
# Khởi động bot
# ==============================
def main():
    TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
    if not TELEGRAM_TOKEN:
        print("❌ Thiếu TELEGRAM_TOKEN trong biến môi trường.")
        return

    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("🤖 Bot đang chạy...")
    app.run_polling()

if __name__ == "__main__":
    main()
