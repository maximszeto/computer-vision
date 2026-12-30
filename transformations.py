import numpy as np
import matplotlib.pyplot as plt
import cv2

def crop(img, y_start, y_end, x_start, x_end):
    cropped = img[y_start:y_end, x_start:x_end] 
    return cropped

def grayscale(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray 

def resize(img, width, height):
    new = cv2.resize(img, (width, height))
    return new

def rotate(img, degrees):
    rotated = cv2.rotate(img, degrees)
    return rotated

def brightness(img, contrast, brightness):
    adjusted = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)
    return adjusted

def blur(img, kernel_shape):
    blurred = cv2.blur(img, kernel_shape) 
    return blurred

def sharpen(img):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],], dtype=np.float32)
    sharpened = cv2.filter2D(img, -1, kernel)
    return sharpened

def edge(img):
    gray = grayscale(img)
    blurred = blur(gray, (8,1)) 
    edges = cv2.Canny(blurred, 8, 15)
    return edges


