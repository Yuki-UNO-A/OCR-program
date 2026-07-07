from pathlib import Path

from paddleocr import PaddleOCR


def main() -> None:
    image_path = Path("input/sample.png")
    output_dir = Path("output")
    output_file = output_dir / "result.txt"

    if not image_path.exists():
        print(f"画像が見つかりません: {image_path.resolve()}")
        return

    output_dir.mkdir(exist_ok=True)

    ocr = PaddleOCR(
        lang="japan",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    results = ocr.predict(str(image_path))

    extracted_texts: list[str] = []

    for result in results:
        data = result.json
        data = data.get("res", data)

        texts = data.get("rec_texts", [])
        scores = data.get("rec_scores", [])

        for text, score in zip(texts, scores):
            if text and float(score) >= 0.5:
                extracted_texts.append(text)

    output_text = "\n".join(extracted_texts)

    output_file.write_text(output_text, encoding="utf-8")

    print(output_text)
    print(f"\n保存先: {output_file.resolve()}")


if __name__ == "__main__":
    main()