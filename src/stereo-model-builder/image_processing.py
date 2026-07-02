# image_processing.py

# imports
import cv2
import numpy as np

# assuming 8 bit color
def white_balance(image):
    # convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 64), (255, 50, 255))
    
    print(f"Shape of white mask: {white_mask.shape}")
    print(f"Number of white pixels: {np.sum(white_mask > 0)}")

    # calculate the average color of the white areas
    avg_color = cv2.mean(image, mask=white_mask)[:3]
    print(f"Average color of white areas: {avg_color}")

    #image_float = image.astype(np.float32)


def segment_specimen(image):
    """
    Segment the specimen from the background using color thresholding.
    This is a placeholder function and should be replaced with a more robust segmentation method.
    """
    # Convert to HSV color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Define range of colors to segment (this is an example, adjust as needed)
    lower_color = np.array([0, 50, 50])
    upper_color = np.array([10, 255, 255])

    # Threshold the HSV image to get only the desired colors
    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Bitwise-AND mask and original image
    segmented_image = cv2.bitwise_and(image, image, mask=mask)

    return segmented_image