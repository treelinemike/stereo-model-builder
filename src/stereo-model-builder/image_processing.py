# image_processing.py

# imports
from email.mime import image

import cv2 as cv
import numpy as np

def locate_center_of_specimen(image, debug = False):
    """
    Find center of reddest section of image after blurring
    """
    # Convert to grayscale
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)   # note: opencv uses H: 0-180, S: 0-255, V: 0-255
    max_hue = np.max(hsv[:,:,0])
    if debug:
        print(f"Max hue value: {max_hue}")

    # red_mask = cv.inRange(hsv, (0, 40, 40), (179, 255, 240)) & (cv.inRange(hsv,(0,0,0),(18,255,255)) | cv.inRange(hsv, (171, 0, 0), (180, 255, 255)))
    # cv.imshow("Color Mask (hue)",red_mask)
    # cv.waitKey(0)

    red_mask = cv.inRange(hsv, (0, 0, 0), (18, 255, 255)) | cv.inRange(hsv, (171, 0, 0), (180, 255, 255))
    if debug:
        cv.imshow("Finding centroid",red_mask)
        cv.waitKey(0)

    red_mask = red_mask & cv.inRange(hsv, (0, 13, 0), (180, 255, 255))
    if debug:
        cv.imshow("Finding centroid",red_mask)
        cv.waitKey(0)

    kernel_disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2,2))
    red_mask = cv.morphologyEx(red_mask, cv.MORPH_OPEN, kernel_disk)
    if debug:
        cv.imshow("Finding centroid",red_mask)
        cv.waitKey(0)

    kernel_smooth = np.ones((100, 100), np.float32) / 10000
    red_mask = cv.filter2D(red_mask, -1, kernel_smooth)
    if debug:
        cv.imshow("Finding centroid",red_mask)
        cv.waitKey(0)   

    blur_threshold = (red_mask.max()+red_mask.min()) * 0.5  # orignally this was subtraction, unlikely to be very different if black pixels present
    red_mask = cv.threshold(red_mask, blur_threshold, 255, cv.THRESH_BINARY)[1] # secon output is thresholded image
 
    # find the centroid of the largest region in red_mask
    (num_labels, labels, stats, centroids) = cv.connectedComponentsWithStats(red_mask,connectivity=8, ltype=cv.CV_32S)
    
    if debug:
        print(f"Number of connected components found: {num_labels}" )
        print(f"Shape of labels: {labels.shape}")  # stats[0] is the background
        print(f"stats[0]: {stats[0]}")  # stats[0] is the background
        print(f"stats[1:]: {stats[1:]}")
    stats = stats[1:]  # remove the background label
    centroids = centroids[1:]  # remove the background label
    label = np.argmax(stats[:, cv.CC_STAT_AREA])  # find the largest component
    label_val = label + 1  # add 1 to get the label value in the labels array
    cX, cY = centroids[label]
    
    mask = np.ones(labels.shape, dtype=np.int32)
    mask = cv.compare(labels, label_val*mask, cv.CMP_EQ)
    if debug:
        cv.imshow("Finding centroid",mask)
        cv.waitKey(0)

    # plot centroid on the image
    im_with_centroid = cv.circle(image, (int(cX), int(cY)), 8, (255, 255, 255), -1)
    im_with_centroid = cv.circle(im_with_centroid, (int(cX), int(cY)), 5, (0, 255, 0), -1)
    if debug:
        cv.imshow("Finding centroid", im_with_centroid)   
        cv.waitKey(0)
        cv.destroyAllWindows()

    # return the centroid coordinates
    return (cX, cY)

# assuming 8 bit color
def white_balance(image, debug = False):
    # convert to HSV
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)  # note: opencv uses H: 0-180, S: 0-255, V: 0-255
    white_mask = cv.inRange(hsv, (0, 0, 64), (180, 51, 255))
    
    if debug:
        print(f"Shape of white mask: {white_mask.shape}")
        print(f"Number of white pixels: {np.sum(white_mask > 0)}")

    # calculate the average color of the white areas
    avg_color = cv.mean(image, mask=white_mask)[:3]
    if debug:
        print(f"Average color of white areas: {avg_color}")

    image[:,:,0] = np.clip(image[:,:,0] * (255.0 / avg_color[0]), 0, 255)
    image[:,:,1] = np.clip(image[:,:,1] * (255.0 / avg_color[1]), 0, 255)
    image[:,:,2] = np.clip(image[:,:,2] * (255.0 / avg_color[2]), 0, 255)

    return image.astype('uint8')


def segment_specimen(image):
    """
    Segment the specimen from the background using color thresholding.
    This is a placeholder function and should be replaced with a more robust segmentation method.
    """
    # Convert to HSV color space
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)   # note: opencv uses H: 0-180, S: 0-255, V: 0-255

    # Define range of colors to segment (this is an example, adjust as needed)
    lower_color = np.array([0, 50, 50])
    upper_color = np.array([10, 255, 255])

    # Threshold the HSV image to get only the desired colors
    mask = cv.inRange(hsv, lower_color, upper_color)

    # Bitwise-AND mask and original image
    segmented_image = cv.bitwise_and(image, image, mask=mask)

    return segmented_image