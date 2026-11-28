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

st.set_page_config(page_title="IR-Vision RAG", layout="wide")
st.title("📊 IR-Vision RAG（決算資料アナリスト）")
st.caption("決算説明資料PDFのグラフ・表を画像ベースで読み取り、根拠スライド付きで回答します。")

# サイドバー：PDFアップロードとインデックス登録
with st.sidebar:
    st.header("1. IR資料の登録")
    uploaded_file = st.file_uploader("決算説明資料（PDF）をアップロード", type=["pdf"])

    if uploaded_file is not None:
        if st.button("PDFを解析してDBに登録", type="primary"):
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

            st.success(f"登録完了！ ({len(pages)}ページ / {elapsed:.1f}秒)")

    st.divider()
    top_k = st.slider("参照するスライド枚数 (Top-K)", min_value=1, max_value=5, value=3)

# メインエリア：質問入力と結果表示
st.header("2. 資料への質問")
question = st.text_input(
    "質問を入力してください",
    placeholder="例：売上高や営業利益の前期比増減と、その主な要因を教えてください。",
)

if st.button("質問する", type="primary") and question:
    try:
        retriever = IRRetriever()

        with st.spinner("関連スライドを検索中..."):
            t0 = time.time()
            hits = retriever.search(question, top_k=top_k)
            search_time = time.time() - t0

        with st.spinner("Geminiがスライド画像を読み取って回答を生成中..."):
            t1 = time.time()
            image_paths = [h["image_path"] for h in hits]
            answer = generate_answer(question, image_paths)
            gen_time = time.time() - t1

        # 計測メトリクスを表示
        m1, m2, m3 = st.columns(3)
        m1.metric("検索時間 (Qdrant)", f"{search_time:.2f} 秒")
        m2.metric("回答生成 (Gemini VLM)", f"{gen_time:.2f} 秒")
        m3.metric("参照スライド数", f"{len(hits)} 枚")

        st.divider()

        # 左に回答、右に根拠スライド画像を並列表示
        col_ans, col_img = st.columns([1.2, 1])

        with col_ans:
            st.subheader("📝 AIアナリストの回答")
            st.markdown(answer)

        with col_img:
            st.subheader("🖼️ 参照した根拠スライド")
            for h in hits:
                st.image(
                    h["image_path"],
                    caption=f"Page {h['page_number']} (類似度スコア: {h['score']})",
                    use_container_width=True,
                )

    except Exception as e:
        st.error(f"エラーが発生しました: {e}")