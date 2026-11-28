import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from PIL import Image

load_dotenv()


def generate_answer(question: str, image_paths: list[str]) -> str:
    """
    検索でヒットした複数のスライド画像と質問をGeminiに渡し、
    根拠ページを明示した回答を生成する。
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

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=contents,
    )
    return response.text


if __name__ == "__main__":
    # 単体動作確認用：グラフや表があるページ番号を指定してテスト
    test_images = ["data/pages/sample/page_003.png"]
    test_question = "このスライドに書かれている主な数値やポイントを簡潔にまとめてください。"

    print("Geminiに問い合わせ中...")
    answer = generate_answer(test_question, test_images)
    print("\n--- 回答 ---")
    print(answer)