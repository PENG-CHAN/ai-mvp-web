import os
import base64
from flask import Flask, render_template, request, jsonify
from openai import OpenAI

app = Flask(__name__)

# 讀環境變數 OPENAI_API_KEY，如果沒設定會在這裡報錯
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ocr", methods=["POST"])
def ocr():
    """接收圖片，請 OpenAI 幫忙做 OCR，回傳題目文字。"""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # 圖片轉 base64 data URL
    img_bytes = file.read()
    b64_image = base64.b64encode(img_bytes).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{b64_image}"

    try:
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",  # 有 vision 的模型
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一個 OCR 助理，請把圖片中的題目與選項逐字轉寫成純文字。"
                        "不要解題，不要加任何說明，只輸出題目與選項本身。"
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "請精確轉寫圖片中的所有文字（包含題目與選項）。",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                    ],
                },
            ],
            max_tokens=800,
        )

        text = resp.choices[0].message.content.strip()
        return jsonify({"text": text})

    except Exception as e:
        print("OCR error:", e)
        return jsonify({"error": "OCR failed"}), 500


@app.route("/solve", methods=["POST"])
def solve():
    """接收題目文字，請 OpenAI 解題，回傳答案+解析。"""
    data = request.get_json() or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Missing question"}), 400

    try:
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一位台灣高中學測家教老師。"
                        "請根據學生提供的題目，先給出『最可能的正確答案』，"
                        "再用條列式說明解題步驟，最後提醒一個常見錯誤點。"
                        "回答使用繁體中文。"
                    ),
                },
                {
                    "role": "user",
                    "content": question,
                },
            ],
            max_tokens=800,
        )

        answer = resp.choices[0].message.content.strip()
        return jsonify({"answer": answer})

    except Exception as e:
        print("Solve error:", e)
        return jsonify({"error": "Solve failed"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
