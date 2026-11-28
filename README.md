# IR-Vision RAG

企業の決算説明資料（PDF）を対象とした、マルチモーダルRAGシステムです。
従来のOCR＋テキストRAGでは読み取りが破綻しやすい**グラフ・表・レイアウト情報**を、ページ画像のままVLM（Vision-Language Model）に渡すことで、数値の根拠ページ付きで正確に回答することを目指しています。

## アーキテクチャ（処理フロー）

```mermaid
graph LR
    A[IR資料 PDF] --> B[PyMuPDF<br>ページ画像化 & テキスト抽出]
    B --> C[Gemini Embedding]
    C --> D[(Qdrant<br>ベクトルDB)]
    E[ユーザーの質問] --> C
    D --> F[上位Kページを取得]
    F --> G[該当ページ画像 + 質問]
    G --> H[Gemini VLM<br>根拠付き回答生成]
```

## 技術スタック

* **PDF処理**: PyMuPDF (`pymupdf`)
* **ベクトルDB**: Qdrant (Docker Compose)
* **Embedding / VLM**: Google Gemini API (`gemini-embedding-001`, `gemini-3.8-flash`)
* **Backend / Frontend**: FastAPI, Streamlit *(開発中)*

## セットアップ & 動作確認

1. 環境変数の設定
   ```bash
   cp .env.example .env
   # .env 内の GEMINI_API_KEY を設定
   ```
2. Qdrantの起動と依存関係のインストール
   ```bash
   docker compose up -d
   pip install -r backend/requirements.txt
   ```
3. サンプルPDFの配置とパイプライン実行
   `data/sample_pdfs/sample.pdf` に決算説明資料を配置し、以下を実行します。
   ```bash
   python backend/app/services/retriever.py
   ```

## 開発ロードマップ

- [x] PDFのページ画像化・テキスト抽出パイプライン (`pdf_processor.py`)
- [x] Qdrantへのベクトル登録・検索機能 (`retriever.py`)
- [x] スライド画像を用いたVLM回答生成 (`generator.py`)
- [ ] StreamlitによるUI実装（回答＋根拠スライド画像の並列表示）
- [ ] 従来型テキストRAGとの精度・レイテンシ定量比較ベンチマーク