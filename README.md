# 📊 IR-Vision RAG（決算説明資料アナリスト）

決算説明資料（PDF）に含まれるグラフや表を **画像ベース（Vision）** で直接読み取り、根拠スライド付きで分析・回答を生成するマルチモーダルRAGアプリケーションです。

## 📸 デモ画面

![IR-Vision RAG デモ画面](docs/images/demo_result.png)

## 💡 開発背景・解決したい課題

従来のテキスト抽出型RAGでは、決算説明資料に頻出する以下のような視覚情報が欠落し、正確な数値分析が困難でした。

- 棒グラフ・折れ線グラフの推移や増減内訳
- 複雑なレイアウトの連結業績表・セグメント別内訳表
- 注記や単位の対応関係

本アプリではPDFをページ単位で画像化し、ベクトル検索（Qdrant）で関連スライドを絞り込んだ上でVision LLMへ直接画像を渡すことで、**正確な数値の読み取り** と **根拠スライドの可視化** を両立しています。

## ✨ 主な機能

- **PDFアップロード & 自動インデックス化**：決算説明資料PDFをページごとに画像化し、Qdrantへ自動登録
- **高速ベクトル検索**：質問に関連度の高いスライドを類似度スコア付きで抽出（Top-K調整可能）
- **Vision AIによる根拠付き分析**：グラフ・表の数値や増減要因を画像から直接読み取って構造化回答を生成
- **根拠スライドビューア**：参照したスライド画像をタブ切り替えで並べて確認し、回答のファクトチェックが可能
- **処理時間の可視化**：検索時間（Qdrant）・回答生成時間（Groq VLM）・参照スライド数をリアルタイム表示

## 🏗️ アーキテクチャ・技術スタック

```text
[決算説明資料 PDF]
       │
       ▼ (PyMuPDF / Pillow)
[ページ単位で画像化 & テキスト抽出]
       │
       ▼ (Gemini Embedding API)
[Qdrant Vector DB へ登録] ◀── 質問をベクトル化して類似度検索 (Top-K)
                                      │
                                      ▼ (ヒットしたスライド画像をJPEG圧縮)
                          [Groq API / qwen/qwen3.8-27b]
                                      │
                                      ▼
                    [Streamlit UI：回答 + 根拠スライド表示]
```

| レイヤー | 採用技術 | 役割 |
| --- | --- | --- |
| **Frontend** | Streamlit | PDFアップロード、質問UI、根拠スライドのタブ表示 |
| **PDF Processing** | PyMuPDF / Pillow | PDFのページ画像化・リサイズ・JPEG圧縮 |
| **Vector DB** | Qdrant | スライドデータのベクトル保存・高速類似度検索 |
| **Embedding** | Gemini Embedding API | スライド情報のベクトル化 |
| **Vision LLM** | Groq API (`qwen/qwen3.8-27b`) | 検索ヒットしたスライド画像の読み取り・根拠付き回答生成 |

### 設計上の工夫

- **疎結合なモジュール設計**：PDF処理（`pdf_processor.py`）、検索（`retriever.py`）、回答生成（`generator.py`）を分離し、LLMプロバイダの差し替えやモデル変更を1ファイルで完結できる構成にしています。
- **ハイブリッドAPI構成**：EmbeddingにGemini、画像推論に高速なGroq Visionモデルを組み合わせることで、レスポンス速度と安定性を両立しました。
- **画像送信の最適化**：Visionモデル送信時に長辺1024px以下・JPEG圧縮を行うことで、通信負荷とレイテンシを削減しています。

## 📂 ディレクトリ構成

```text
ir-vision-rag/
├── .streamlit/
│   └── config.toml                # UIカラーテーマ設定
├── backend/
│   └── app/
│       └── services/
│           ├── pdf_processor.py   # PDF画像化・テキスト抽出
│           ├── retriever.py       # Gemini Embedding & Qdrant検索
│           └── generator.py       # Groq Vision LLMによる回答生成
├── docs/
│   └── images/
│       └── demo_result.png        # README用デモ画面スクリーンショット
├── frontend/
│   └── app.py                     # Streamlit メインUI
├── .env.example                   # 環境変数テンプレート
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 セットアップ手順

### 1. リポジトリのクローン & 依存パッケージのインストール

```bash
git clone [https://github.com/h410-oss/ir-vision-rag.git](https://github.com/h410-oss/ir-vision-rag.git)
cd ir-vision-rag
pip install -r requirements.txt
```

### 2. 環境変数の設定

プロジェクト直下に `.env` ファイルを作成し、Gemini APIキーとGroq APIキーを設定します。

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

### 3. アプリの起動

```bash
streamlit run frontend/app.py
```

ブラウザで表示されたURL（デフォルト：`http://localhost:8501`）を開き、左サイドバーから決算説明資料PDFを登録して質問を入力してください。