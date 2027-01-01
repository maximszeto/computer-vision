# %%
import numpy as np
import matplotlib.pyplot as plt
import cv2
import transformations
import importlib
from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")

results = model.predict("/home/t470/Downloads/people.jpg", save=False, verbose=False)
print(results)
for result in results:
    result.show()


result = results[0]
annotated = result.plot()

plt.figure(figsize=(10, 8))
plt.imshow(annotated[:, :, ::-1])
plt.axis("off")
plt.show()

"""
if image is None:
    print("We could not find that image")

image_rgb = cv2.cvtColor(results, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
plt.axis("off")
plt.show()
"""

# %%

