import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"

import urllib.request
import cv2
import numpy as np
from paddleocr import PaddleOCR

print("Downloading image...")
resp = urllib.request.urlopen("https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/doc/imgs_en/img_12.jpg")
image = np.asarray(bytearray(resp.read()), dtype="uint8")
image = cv2.imdecode(image, cv2.IMREAD_COLOR)

print("Initializing PaddleOCR...")
ocr = PaddleOCR(use_angle_cls=True, lang='en')

print("Running OCR...")
result = ocr.ocr(image, cls=True)
print("Done:", result)
