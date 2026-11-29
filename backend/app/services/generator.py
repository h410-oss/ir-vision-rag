import base64
import io
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from PIL import Image

load_dotenv()

GROQ_VISION_MODEL = "qwen/qwen3.8-27b"


def _encode_image_to_base64(path: str, max_size: int = 1024) -> str:
    """画像を長辺1024px以下のJPEGに圧縮してBase64文字列に変換する"""
    img = Image.open(Path(path)).convert("RGB")
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_answer(question: str, image_paths: list[str]) -> str:
    """
    検索でヒットしたスライド画像と質問をGroqのVisionモデルに渡し、
    根拠ページを明示した回答を生成する。
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY が .env に設定されていません。")

    client = Groq(api_key=api_key, timeout=60.0)

    prompt = f"""
あなたはプロの財務・IRアナリストです。
提供された決算説明資料のスライド画像のみを根拠として、以下の質問に日本語で正確に回答してください。

ルール:
- グラフや表の数値は、単位を含めて正確に読み取ること。
- 回答の根拠となったページ番号やグラフ名を明記すること。
- 画像から読み取れない情報は推測せず「資料に記載がありません」と答えること。

質問: {question}
"""

    # qwen/qwen3.8-27b は最大3枚まで画像入力に対応
    target_paths = image_paths[:3]
    content = [{"type": "text", "text": prompt}]
    for path in target_paths:
        b64_img = _encode_image_to_base64(path)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
            }
        )

    print(f"[Groq / {GROQ_VISION_MODEL}] へ送信中... (画像 {len(target_paths)} 枚)")
    response = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0.2,
    )
    print(f"[Groq / {GROQ_VISION_MODEL}] から回答を受信しました。")
    return response.choices[0].message.content