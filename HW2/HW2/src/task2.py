# Modified from source
# # Source - Adam Czajka, Jin Huang, September 2019

import cv2
import numpy as np
from skimage import measure
from sys import platform as sys_pf
import warnings
warnings.filterwarnings("ignore")

if sys_pf == 'darwin':
    import matplotlib
    matplotlib.use("TKAgg")
import matplotlib.pyplot as plt
plt.plot()

# Read the image into grayscale
sample = cv2.imread('../data/breakfast2.png')

sample_small = cv2.resize(sample, (640, 480))
cv2.imshow('Grey scale image',sample_small)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Convert the original image to HSV
# and take H channel for further calculations
sample_hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
sample_h = sample_hsv[:, :, 0]

# Show the H channel of the image
sample_small = cv2.resize(sample_h, (640, 480))
cv2.imshow('H channel of the image',sample_small)
cv2.imwrite("t2_hchannel_image.png", sample_small)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Convert the original image to grayscale
sample_grey = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)

# Show the grey scale image
sample_small = cv2.resize(sample_grey, (640, 480))
cv2.imshow('Grey scale image',sample_small)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Binarize the image using Otsu's method
ret1, binary_image = cv2.threshold(sample_grey, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

sample_small = cv2.resize(binary_image, (640, 480))
cv2.imshow('Image after Otsu''s thresholding',sample_small)
cv2.waitKey(0)
cv2.destroyAllWindows()



# *** It's a good place to apply morphological opening, closing and erosion
#First, opening to remove noise and separate the regions a bit
SE = np.ones((6, 6), np.uint8)
binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, SE) 

sample_small = cv2.resize(binary_image, (640, 480))
cv2.imshow('Image after morphological operation 1',sample_small)

#Floodfill to fill the cheerio circles in, to make them read in as 1 object
im_floodfill = binary_image.copy() 
h, w = binary_image.shape[ : 2] 
mask = np.zeros((h + 2, w + 2), np.uint8) 
cv2.floodFill(im_floodfill, mask, (0, 0), 255) 
im_floodfill_inv = cv2.bitwise_not(im_floodfill) 
binary_image = binary_image | im_floodfill_inv   #bitwise OR operation 
sample_small = cv2.resize(binary_image, (640, 480))
cv2.imshow('Image after filling',sample_small)
cv2.imwrite("t2_filled_image.png", sample_small)


SE = np.ones((40, 20), np.uint8)
binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, SE) 
SE = np.ones((10, 20), np.uint8)
binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, SE) 
SE = np.ones((10, 10), np.uint8)
binary_image = cv2.erode(binary_image, SE, iterations = 1)

sample_small = cv2.resize(binary_image, (640, 480))
cv2.imshow('Image after morphological operation 3',sample_small)


cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite("t2_morph_image.png", sample_small)

# Find connected pixels and compose them into objects
labels = measure.label(binary_image)

# Calculate features for each object;
# For task3, since we want to differentiate
# between circular and oval shapes, the major and minor axes may help; we
# will use also the centroid to annotate the final result
properties = measure.regionprops(labels)


# *** Calculate features for each object:
# - some geometrical feature 1 (dimension 1)
# - some intensity/color-based feature 2 (dimension 2)
features = np.zeros((len(properties), 2))


# get average hue of region: https://stackoverflow.com/questions/64407611/opencv-python-get-average-rgb-around-point
for i in range(0, len(properties)):
    features[i, 0] = properties[i].area


    # sample_hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    # sample_h = sample_hsv[:, :, 0] 
    # region_mask = (labels == properties[i].label)
    # region_hue = hsv_image[region_mask][:,0] #h channel

    region_mask = (labels == properties[i].label)
    region_hue = sample_h[region_mask]

    mean_h = np.mean(region_hue)
    features[i, 1] = mean_h


    # features[i, 1] = ***


# Show our objects in the feature space
plt.plot(features[:, 0],features[:, 1], 'ro')
plt.xlabel('Feature 1: Size')
plt.ylabel('Feature 2: Hue')
plt.show()



# *** Choose the thresholds for your features
thrF1 = 0.95
thrF2 = 50



# *** It's time to classify, count and display the objects
squares = 0
blue_circles = 0
red_circles = 0

fig, ax = plt.subplots()
ax.imshow(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))

for i in range(0, len(properties)):
    if (features[i, 0] >5001 ):
       squares = squares + 1
       ax.plot(np.round(properties[i].centroid[1]), np.round(properties[i].centroid[0]), '.g', markersize=15)

    if (features[i, 0] <5000) and features[i, 1] > 50:
       blue_circles = blue_circles + 1
       ax.plot(np.round(properties[i].centroid[1]), np.round(properties[i].centroid[0]), '.b', markersize=15)

    if (features[i, 0] <5000) and features[i, 1]< 49:
       red_circles = red_circles + 1
       ax.plot(np.round(properties[i].centroid[1]), np.round(properties[i].centroid[0]), '.r', markersize=15)
plt.savefig("t2_result.png") 
plt.show()


# That's all! Let's display the result:
print("I found %d squares, %d blue donuts, and %d red donuts." % (squares, blue_circles, red_circles))
