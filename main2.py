from pathlib import Path

from paddleocr import PaddleOCR


def main() -> None:
    input_dir = Path("input")
    output_dir = Path("output")

    output_dir.mkdir(exist_ok=True)

    # 対応する画像形式
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    image_files = sorted(
        file
        for file in input_dir.iterdir()
        if file.is_file() and file.suffix.lower() in image_extensions
    )

    if not image_files:
        print("inputフォルダに画像がありません。")
        return

    # OCRモデルは最初に1回だけ読み込む
    ocr = PaddleOCR(
        lang="japan",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    success_count = 0
    error_count = 0

    for index, image_path in enumerate(image_files, start=1):
        print(f"[{index}/{len(image_files)}] 処理中: {image_path.name}")

        try:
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

            # 元画像と同じ名前でtxtを作る
            output_file = output_dir / f"{image_path.stem}.txt"
            output_file.write_text(output_text, encoding="utf-8")

            print(f"  保存完了: {output_file}")
            success_count += 1

        except Exception as error:
            print(f"  エラー: {error}")
            error_count += 1

    print("\n処理完了")
    print(f"成功: {success_count}枚")
    print(f"失敗: {error_count}枚")


if __name__ == "__main__":
    main()