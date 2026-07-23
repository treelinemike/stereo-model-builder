# image_processing.py

# imports
from email.mime import image

import cv2 as cv
from cv2.gapi import mask
import numpy as np

def segment_specimen(im, approx_centroid, debug=False):

    if debug:
        print(f"Segmenting region close to {approx_centroid}")

    # convert to HSV and find regions with >22% saturation
    hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)   # note: opencv uses H: 0-180, S: 0-255, V: 0-255
    mask = cv.inRange(hsv, (0, 56, 0), (180, 255, 255))
    
    # open then close image
    kernel_disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2,2))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel_disk)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel_disk)
    if debug:
        cv.imshow("Segmenting specimen",mask)
        cv.waitKey(0)

    # remove stringy edges
    # in MATLAB we did this after region detection, but that yields a
    kernel_disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3,3))
    mask = cv.morphologyEx(mask, cv.MORPH_ERODE, kernel_disk)
    if debug:
        cv.imshow("Segmenting specimen",mask)
        cv.waitKey(0)

    # find connected regions
    (num_labels, labels, stats, centroids) = cv.connectedComponentsWithStats(mask,connectivity=8, ltype=cv.CV_32S)
    stats = stats[1:]  # remove the background label
    centroids = centroids[1:]  # remove the background label
    
    # find the region closest to the approximate centroid
    dists = np.array([]) 
    for centroid in centroids:
        dists = np.append(dists,np.linalg.norm(centroid - approx_centroid))
    minidx = np.argmin(dists)
    minval = dists[minidx]
    if debug:
        print(f"Minval: {minval} at minidx: {minidx}")
    

    # extract the identified region
    mask = np.ones(labels.shape, dtype=np.int32)
    mask = cv.compare(labels, (minidx + 1)*mask, cv.CMP_EQ)
    if debug:
        cv.imshow("Segmenting specimen",mask)
        cv.waitKey(0)
    
    # Find ONLY the external contours
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    # Create a blank mask and draw the filled contours (-1 thickness fills the shape)
    filled_image = np.zeros_like(mask)
    cv.drawContours(filled_image, contours, -1, (255), thickness=cv.FILLED)
    if debug:
        cv.imshow("Segmenting specimen",filled_image)
        cv.waitKey(0)

    # Bitwise-AND mask and original image
    segmented_image = cv.bitwise_and(im, im, mask=filled_image)
    if debug:
        cv.imshow("Segmenting specimen",segmented_image)
        cv.waitKey(0)
    
    return segmented_image

def locate_center_of_specimen(im, debug = False):
    """
    Find center of reddest section of image after blurring
    Returns coordinates of centroid of reddest region
    This point can be used to later select the correct region during segmentation
    """
    # convert to HSV
    hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)   # note: opencv uses H: 0-180, S: 0-255, V: 0-255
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

    # plot centroid on the image
    if debug:
        mask = np.ones(labels.shape, dtype=np.int32)
        mask = cv.compare(labels, label_val*mask, cv.CMP_EQ)
        cv.imshow("Finding centroid",mask)
        cv.waitKey(0)
        im_with_centroid = im.copy() # copy image so we don't mess with the original 
        im_with_centroid = cv.circle(im_with_centroid, (int(cX), int(cY)), 8, (255, 255, 255), -1)
        im_with_centroid = cv.circle(im_with_centroid, (int(cX), int(cY)), 5, (0, 255, 0), -1)
        cv.imshow("Finding centroid", im_with_centroid)   
        cv.waitKey(0)
        cv.destroyAllWindows()

    # return the centroid coordinates
    return (cX, cY)


def white_balance(im, debug = False):
    """
    White balance image
    Assumes 8 bit color
    Returns the white balanced image (vs. operating on original)
    """
    # convert to HSV
    hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)  # note: opencv uses H: 0-180, S: 0-255, V: 0-255
    white_mask = cv.inRange(hsv, (0, 0, 64), (180, 51, 255))
    
    if debug:
        print(f"Shape of white mask: {white_mask.shape}")
        print(f"Number of white pixels: {np.sum(white_mask > 0)}")

    # calculate the average color of the white areas
    avg_color = cv.mean(im, mask=white_mask)[:3]
    if debug:
        print(f"Average color of white areas: {avg_color}")

    # adjust output image setting average white value as fully white
    imout = im.copy()
    imout[:,:,0] = np.clip(imout[:,:,0] * (255.0 / avg_color[0]), 0, 255)
    imout[:,:,1] = np.clip(imout[:,:,1] * (255.0 / avg_color[1]), 0, 255)
    imout[:,:,2] = np.clip(imout[:,:,2] * (255.0 / avg_color[2]), 0, 255)

    return imout.astype('uint8')