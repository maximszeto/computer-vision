def crop(img, y_start, y_end, x_start, x_end):
    cropped = img[y_start:y_end, x_start:x_end] 
    return cropped

