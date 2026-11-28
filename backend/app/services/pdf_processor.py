from pathlib import Path
import fitz  # PyMuPDF


def process_pdf(pdf_path: str, output_dir: str = "data/pages", dpi: int = 150) -> list[dict]:
    """
    PDFの各ページを高解像度PNG画像に変換し、比較用のテキストも同時に抽出する。
    """
    pdf_file = Path(pdf_path)
    out_path = Path(output_dir) / pdf_file.stem
    out_path.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_file)
    pages_data = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # 1. マルチモーダルRAG用：ページをPNG画像として保存
        pix = page.get_pixmap(dpi=dpi)
        image_path = out_path / f"page_{page_num + 1:03d}.png"
        pix.save(image_path)

        # 2. 比較用（従来型テキストRAG用）：テキストを抽出
        text = page.get_text("text").strip()

        pages_data.append({
            "doc_name": pdf_file.name,
            "page_number": page_num + 1,
            "image_path": str(image_path),
            "text": text,
        })

    doc.close()
    return pages_data


if __name__ == "__main__":
    # 単体動作確認用
    sample = "data/sample_pdfs/sample.pdf"
    results = process_pdf(sample)
    print(f"完了: {len(results)} ページを変換しました。")
    print(f"1ページ目の画像: {results[0]['image_path']}")
    print(f"1ページ目のテキスト抜粋: {results[0]['text'][:100]}...")