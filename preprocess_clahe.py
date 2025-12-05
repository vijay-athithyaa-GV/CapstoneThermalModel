import cv2
import numpy as np
from datetime import datetime

def returnName():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    input_path=r"./HighLoad/IMG-20251105-WA0084.jpg"
    img = cv2.imread(input_path)  # read color image

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    b, g, r = cv2.split(img)
    b = clahe.apply(b)
    g = clahe.apply(g)
    r = clahe.apply(r)
    enhanced = cv2.merge([b, g, r])

    """cv2.imshow('Original', img)
    cv2.imshow('Enhanced', enhanced)"""
    #cv2.waitKey(0)
    cv2.destroyAllWindows()
    filepath = f"./enhanced/{timestamp}.jpg"
    cv2.imwrite(filepath, enhanced)
    return filepath