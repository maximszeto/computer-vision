import numpy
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