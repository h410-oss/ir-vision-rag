import sys
import time
from pathlib import Path
import streamlit as st

# backendのモジュールを読み込めるようにパスを追加
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend" / "app" / "services"))

from pdf_processor import process_pdf
from retriever import IRRetriever
from generator import generate_answer

st.set_page_config(
    page_title="IR-Vision RAG | 決算資料アナリスト",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# カスタムCSS（金融・IRダッシュボード風デザイン）
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        padding: 1.6rem 2rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    .score-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# セッション状態の初期化
if "question_input" not in st.session_state:
    st.session_state.question_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ヘッダーバナー
st.markdown(
    """
    <div class="hero-header">
        <p class="hero-title">📊 IR-Vision RAG</p>
        <p class="hero-subtitle">決算説明資料PDFのグラフ・表をVision AIが直接読み取り、根拠スライド付きで分析・回答します</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# サイドバー：PDFアップロードと設定
with st.sidebar:
    st.markdown("### 📁 1. IR資料の登録")
    uploaded_file = st.file_uploader(
        "決算説明資料（PDF）をアップロード",
        type=["pdf"],
        help="グラフや表を含む決算説明資料PDFに対応しています。",
    )

    if uploaded_file is not None:
        if st.button("PDFを解析してDBに登録", type="primary", use_container_width=True):
            save_dir = ROOT_DIR / "data" / "sample_pdfs"
            save_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = save_dir / uploaded_file.name

            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("PDFを画像化 & Qdrantに登録中..."):
                start_t = time.time()
                pages = process_pdf(str(pdf_path))
                retriever = IRRetriever()
                retriever.index_pages(pages)
                elapsed = time.time() - start_t

            st.success(f"登録完了！（{len(pages)}ページ / {elapsed:.1f}秒）")

    st.divider()
    st.markdown("### ⚙️ 2. 検索設定")
    top_k = st.slider(
        "参照するスライド枚数 (Top-K)",
        min_value=1,
        max_value=3,
        value=3,
        help="Visionモデルへ渡す関連スライドの枚数（最大3枚）",
    )

    st.divider()
    st.caption("**System Stack**\n- Vector DB: Qdrant\n- Embedding: Gemini Embedding\n- Vision LLM: Groq (Qwen3.8-27B)")

# サンプル質問チップ
st.markdown("#### 💬 資料への質問")
sample_questions = [
    "売上高と営業利益の前期比増減、および主な要因を教えて",
    "セグメント別の業績ハイライトを簡潔にまとめて",
    "通期業績予想に対する進捗状況や今後の見通しは？",
]
q_cols = st.columns(len(sample_questions))
for idx, sq in enumerate(sample_questions):
    if q_cols[idx].button(f"💡 {sq[:18]}...", use_container_width=True, help=sq):
        st.session_state.question_input = sq

# 質問入力フォーム
with st.form("question_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        question = st.text_input(
            "質問を入力してください",
            value=st.session_state.question_input,
            placeholder="例：売上高や営業利益の前期比増減と、その主な要因を教えてください。",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("分析する", type="primary", use_container_width=True)

if submitted and question.strip():
    st.session_state.question_input = question.strip()
    try:
        retriever = IRRetriever()

        with st.spinner("関連スライドを検索中..."):
            t0 = time.time()
            hits = retriever.search(question.strip(), top_k=top_k)
            search_time = time.time() - t0

        with st.spinner("Vision AIがスライド画像を読み取って回答を生成中..."):
            t1 = time.time()
            image_paths = [h["image_path"] for h in hits]
            answer = generate_answer(question.strip(), image_paths)
            gen_time = time.time() - t1

        st.session_state.last_result = {
            "question": question.strip(),
            "hits": hits,
            "answer": answer,
            "search_time": search_time,
            "gen_time": gen_time,
        }

    except Exception as e:
        st.error(f"エラーが発生しました: {e}")

# 結果表示エリア
if st.session_state.last_result:
    res = st.session_state.last_result
    hits = res["hits"]

    # 計測メトリクス
    m1, m2, m3 = st.columns(3)
    m1.metric("🔍 検索時間 (Qdrant)", f"{res['search_time']:.2f} 秒")
    m2.metric("🤖 回答生成 (Groq VLM)", f"{res['gen_time']:.2f} 秒")
    m3.metric("📑 参照スライド数", f"{len(hits)} 枚")

    st.markdown("")

    # 左：回答カード / 右：タブ切り替え式スライドビューア
    col_ans, col_img = st.columns([1.25, 1], gap="large")

    with col_ans:
        with st.container(border=True):
            st.markdown("### 📝 AIアナリストの回答")
            st.markdown(res["answer"])

    with col_img:
        with st.container(border=True):
            st.markdown("### 🖼️ 参照した根拠スライド")
            if hits:
                tab_labels = [f"Page {h['page_number']}" for h in hits]
                tabs = st.tabs(tab_labels)
                for tab, h in zip(tabs, hits):
                    with tab:
                        st.markdown(
                            f'<span class="score-badge">類似度スコア: {h["score"]:.4f}</span>',
                            unsafe_allow_html=True,
                        )
                        st.image(h["image_path"], use_container_width=True)
            else:
                st.info("関連するスライドが見つかりませんでした。")