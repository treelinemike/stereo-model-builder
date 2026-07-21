#!/usr/bin/env python3

# imports
import os
from pathlib import Path
import cv2
import subprocess
import numpy as np
from image_processing import white_balance, segment_specimen, locate_center_of_specimen

# parameters
image_directory = Path("G:/Shared drives/Halter-Paydarfar-Pastel Research/Specimen Imaging/data_clinical_deidentified/1697-006/stereo/exvivo/rect")

# clear terminal
subprocess.run('cls' if os.name == 'nt' else 'clear', shell=True)

# generate list of files in the directory
image_files = [f for f in image_directory.iterdir() if f.is_file() and f.suffix.lower() in ('.tif')]
print(f"Found {len(image_files)} image files in the directory:")
for image_file in image_files:
    print(image_file.name)
image_files.sort(key=lambda x: x.name)

# storage for matching 
all_kp = []
all_des = []
previm = None

# load images sequentially
for fidx in range(len(image_files)):
    image_file = image_files[fidx]

    # load image and convert to 8 bit
    print(f"Loading image: {image_file.name}")  
    im = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
    ratio = np.amax(im) / 255       
    im = (im / ratio).astype('uint8')

    # white balance the image
    imwb = white_balance(im)
    # cv2.imshow("Original(L) and White Balanced (R)", cv2.hconcat([im, imwb]))
    # cv2.waitKey(0)
    # continue
    im = imwb 
    
    locate_center_of_specimen(im)
    continue

    
    # find akaze features in image
    im_bw = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    akaze = cv2.AKAZE_create()
    keypoints, descriptors = akaze.detectAndCompute(im_bw, None) 
    all_kp.append(keypoints)
    all_des.append(descriptors)
    # print(f"Found {len(keypoints)} keypoints in the image.")
    for idx in range(len(keypoints)):
        kp = keypoints[idx]
        descriptor = descriptors[idx]
        print(f"Keypoint at ({kp.pt[0]:.2f}, {kp.pt[1]:.2f}) with size {kp.size:.2f} and angle {kp.angle:.2f} with descriptor length {len(descriptor)}")
    

    # add keypoints to image
    im = cv2.drawKeypoints(im, keypoints, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)    

    # add filename text to top left corner of image
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1  
    cv2.putText(im, image_file.name, (10, 30), font, font_scale, (255, 255, 255), 2)    
    cv2.imshow("Image", im) 

    cv2.waitKey(0)

    # match with previous image
    if fidx > 0:
        # create BFMatcher object
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # match descriptors
        matches = bf.match(all_des[fidx-1], all_des[fidx])

        # sort matches by distance
        matches = sorted(matches, key=lambda x: x.distance)

        # draw matches
        im_matches = cv2.drawMatches(prev_im, all_kp[fidx-1], im, all_kp[fidx], matches[:20], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imshow("Matches", im_matches)

    prev_im = im

    # wait for key press
    cv2.waitKey(0)



