import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError
from PIL import Image

load_dotenv()


def generate_answer(question: str, image_paths: list[str], max_retries: int = 3) -> str:
    """
    検索でヒットした複数のスライド画像と質問をGeminiに渡し、
    根拠ページを明示した回答を生成する（503混雑時の自動リトライ付き）。
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY が .env に設定されていません。")

    client = genai.Client(api_key=api_key)

    prompt = f"""
あなたはプロの財務・IRアナリストです。
提供された決算説明資料のスライド画像のみを根拠として、以下の質問に正確に回答してください。

ルール:
- グラフや表の数値は、単位を含めて正確に読み取ること。
- 回答の根拠となったページ番号やグラフ名を明記すること。
- 画像から読み取れない情報は推測せず「資料に記載がありません」と答えること。

質問: {question}
"""

    contents = [prompt]
    for path in image_paths:
        contents.append(Image.open(Path(path)))

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=contents,
            )
            return response.text
        except ServerError as e:
            if attempt < max_retries - 1:
                wait_sec = 5 * (attempt + 1)
                print(f"API混雑中 (503)。{wait_sec}秒待って再試行します... ({attempt + 1}/{max_retries})")
                time.sleep(wait_sec)
            else:
                raise e