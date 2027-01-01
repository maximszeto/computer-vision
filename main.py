# %%
import numpy as np
import matplotlib.pyplot as plt
import cv2
import transformations
import importlib

importlib.reload(transformations)


image = cv2.imread("/home/t470/Downloads/cloud.jpg")
if image is None:
    print("Could not find that image")
#image = transformations.crop(image, 2500,2800,4000,4200)
#image = transformations.grayscale(image)
#image = transformations.resize(image, 5000, 5000)
#image = transformations.rotate(image, cv2.ROTATE_180)
#image = transformations.brightness(image, 0.75, -25)
#image = transformations.blur(image, (150,150))
#image = transformations.sharpen(image)
image = transformations.edge(image)

if len(image.shape) == 3:
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.axis("off")
    plt.show()


if len(image.shape) == 2:
    #image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image, cmap="gray")
    plt.axis("off")
    plt.show()

print(type(image))
print(image.shape)
print(image.dtype)
# %%

# %%

camera = cv2.VideoCapture(0)

frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, 20.0, (frame_width, frame_height))

while True:
    ret, frame = camera.read()

    out.write(frame)

    cv2.imshow("Camera", frame)
    
    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
out.release()
cv2.destroyAllWindows()
# %%