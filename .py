# 这个项目目前的 C API 还是太复杂，不够开箱即用。

# 我下面的是用 python 写的伪代码，仅用于描述我的想法, 然后你把这个项目的 C API 按照这个想法设计

# 结构体部分 START

type Point = tuple[int, int]
type RetcCorners = tuple[Point, Point, Point, Point]


class OcrImage:
    # 按照现在的实现, 格式转换交给调用者处理
    data: bytes  # /* Top-down BGR8, borrowed only during ocr_predict. */
    width: int
    height: int
    stride: int  # /* Bytes between rows. Zero means width * 3. */


class Token:
    character: str
    offset: float
    score: float


class DetResult:
    corners: RetcCorners
    score: float


class OcrResult(DetResult):
    tokens: list[Token]


# 结构体部分 END


# API 部分 START

# 关于 ocr_create_detector 和 ocr_create_recognizer 内部的实现：建议返回可复用 Modle 句柄，应该只提供模型部分，不对 Predict 产出的数据负责，无其他负担


def ocr_create_detector(model_dir: str, max_side: int, threshold: float) -> object: ...
def ocr_create_recognizer(model_dir: str) -> object: ...
def destroy_model(model: object) -> None: ...


def det_predict(detector: object, image: OcrImage) -> list[DetResult]: ...


# 需要注明的是 rec_predict 传入的 image 是一个裁剪后的纯文字图片，而非原始图片，而 det_predict 传入的是原始图片
def rec_predict(recognizer: object, image: OcrImage) -> list[Token]: ...


def crop_rects(rects: list[RetcCorners], image: OcrImage) -> list[OcrImage]: ...


def ocr_predict(detector: object, recognizer: object, image: OcrImage) -> list[OcrResult]: ...


# API 部分 END


# 以下是用法示例，下方代码仅作意图表示，真正的代码应该是 C/C++
# 此处的函数是调用方准备的，不在本项目里。


def load_as_ocr_image(file: str) -> OcrImage: ...


if __name__ == "__main__":
    ocr_image = load_as_ocr_image("image.png")
    det_model_dir = "/path/to/detector/"
    rec_model_dir = "/path/to/recognizer/"
    max_side = 768
    threshold = 0.45

    detector = ocr_create_detector(det_model_dir, max_side, threshold)
    recognizer = ocr_create_recognizer(rec_model_dir)

    # 第一种用法
    result = ocr_predict(detector, recognizer, ocr_image)
    # 第二种用法
    dec_results = det_predict(detector, ocr_image)
    rects = [result.corners for result in dec_results]
    text_images = crop_rects(rects, ocr_image)
    lines = []
    for img in text_images:
        line = rec_predict(recognizer, img)
        lines.append(line)

    destroy_model(detector)
    destroy_model(recognizer)
