# %%
import numpy as np
import matplotlib.pyplot as plt
import cv2
import transformations
import importlib
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.predict("/home/t470/Downloads/people.jpg", save=False, verbose=False)
print(results)
for result in results:
    result.show()


result = results[0]

for box in result.boxes:

    name = result.names[int(box.cls)]
    confidence = float(box.conf)
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"{name:>8} {confidence:.2f}: ({x1:.0f}, {y1:.0f}) -> ({x2:.0f}, {y2:.0f})")



"""
if image is None:
    print("We could not find that image")

image_rgb = cv2.cvtColor(results, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
plt.axis("off")
plt.show()
"""

# %%

