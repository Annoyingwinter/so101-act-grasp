import json
import cv2
import numpy as np
import requests

B = 'http://127.0.0.1:8765'
img = cv2.imdecode(np.frombuffer(requests.get(B + '/frame', timeout=5).content, np.uint8), 1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

mask = cv2.inRange(hsv, (0, 0, 100), (180, 75, 235))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cands = []
for c in cnts:
    area = cv2.contourArea(c)
    if area < 1500:
        continue
    (x, y), r = cv2.minEnclosingCircle(c)
    circ = 4 * np.pi * area / (cv2.arcLength(c, True) ** 2 + 1e-9)
    cands.append((round(area), round(float(x), 1), round(float(y), 1), round(float(r), 1), round(float(circ), 2)))
print('contours', sorted(cands, reverse=True)[:8])

circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=70,
                           param1=80, param2=35, minRadius=55, maxRadius=150)
if circles is not None:
    out = [[round(float(v), 1) for v in c] for c in circles[0][:8]]
    print('hough', out)
else:
    print('hough none')

cv2.imwrite(r'E:\arm\outputs\brain\frames\measure_now.jpg', img)
