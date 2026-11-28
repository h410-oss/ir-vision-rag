import os
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

COLLECTION_NAME = "ir_slides"
EMBEDDING_MODEL = "gemini-embedding-001"


class IRRetriever:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY が .env に設定されていません。")
        self.genai_client = genai.Client(api_key=api_key)

        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", "6333"))
        self.qdrant = QdrantClient(host=host, port=port)

    def _embed(self, text: str) -> list[float]:
        """テキストをベクトル化する"""
        res = self.genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text or "空白ページ",
        )
        return res.embeddings[0].values

    def index_pages(self, pages_data: list[dict]):
        """PDFの各ページをベクトル化してQdrantに保存する"""
        if not pages_data:
            return

        # 最初の1ページ目でベクトルの次元数を確認し、コレクションを作成
        sample_vec = self._embed(pages_data[0]["text"])
        vector_size = len(sample_vec)

        if self.qdrant.collection_exists(COLLECTION_NAME):
            self.qdrant.delete_collection(COLLECTION_NAME)

        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

        points = []
        for idx, page in enumerate(pages_data):
            vec = sample_vec if idx == 0 else self._embed(page["text"])
            points.append(
                PointStruct(
                    id=idx + 1,
                    vector=vec,
                    payload=page,
                )
            )

        self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Qdrantへ {len(points)} ページを登録しました。")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """質問に関連する上位Kページを検索して返す"""
        query_vec = self._embed(query)
        results = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            limit=top_k,
        ).points

        return [
            {
                "score": round(hit.score, 4),
                "page_number": hit.payload["page_number"],
                "image_path": hit.payload["image_path"],
                "text": hit.payload["text"],
            }
            for hit in results
        ]


if __name__ == "__main__":
    # 単体テスト：PDF処理 → Qdrant登録 → 検索 → Gemini回答までを一気通貫で確認
    from pdf_processor import process_pdf
    from generator import generate_answer

    print("1. PDFを処理中...")
    pages = process_pdf("data/sample_pdfs/sample.pdf")

    print("2. Qdrantに登録中...")
    retriever = IRRetriever()
    retriever.index_pages(pages)

    question = "売上高や営業利益の増減について教えてください。"
    print(f"\n3. 質問で検索中: 「{question}」")
    hits = retriever.search(question, top_k=3)

    for h in hits:
        print(f"  - Page {h['page_number']} (スコア: {h['score']})")

    print("\n4. ヒットしたスライド画像をGeminiに渡して回答生成中...")
    image_paths = [h["image_path"] for h in hits]
    answer = generate_answer(question, image_paths)
    print("\n--- 最終回答 ---")
    print(answer)