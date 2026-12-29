import numpy
import matplotlib.pyplot as plt
import cv2
import transformations

image = cv2.imread("/home/t470/Downloads/cloud.jpg")
if image is None:
    pass
else:
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.axis("off")
    plt.show()

print(type(image))
print(image.shape)
print(image.dtype)