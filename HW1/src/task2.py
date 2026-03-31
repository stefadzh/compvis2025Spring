import PIL
from PIL import Image
from pylab import *
import cv2
from skimage.exposure import rescale_intensity
import numpy as np
import argparse
import statistics

# Apply guassian blur
# subtract guassian blurred photo * original from original to get edge details
# add original plus edge details to get sharpened image 
#


def add_border(image, kernel):
	(iH, iW) = image.shape[:2]
	(kH, kW) = kernel.shape[:2]
	# allocate memory for the output image, taking care to
	# "pad" the borders of the input image so the spatial
	# size (i.e., width and height) are not reduced
	pad = (kW - 1) // 2


	# Get the row of pixels (e.g., the last row of the image)
	bottom_row = image[iH-1, :]
	top_row = image[0, :]
	left_row = image[:, 0]
	right_row = image[:, iW-1]

	# Create a new image with one extra row at the top
	# new_image = Image.new("RGBA", (iW+2, iH + 2))
	new_image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value = 0)

	#pad the rows so they reach the corners:
	top_row_padded = np.pad(top_row, (pad, pad), mode='constant', constant_values=0)
	bottom_row_padded = np.pad(bottom_row, (pad, pad), mode='constant', constant_values=0)
    # Adjust the left and right columns to match the new height
	left_row_padded = np.pad(left_row, (pad, pad), mode='constant', constant_values=0)
	right_row_padded = np.pad(right_row, (pad, pad), mode='constant', constant_values=0)
	
	new_image[0, :] = top_row_padded
	new_image[iH+pad, :] = bottom_row_padded
	new_image[:, 0] = left_row_padded
	new_image[:, iW+pad] = right_row_padded
	return new_image

#image and kernel are numpy arrays
def convolve(image, kernel): # code from https://pyimagesearch.com/2016/07/25/convolutions-with-opencv-and-python/
	# grab the spatial dimensions of the image, along with
	# the spatial dimensions of the kernel
	(iH, iW) = image.shape[:2]
	(kH, kW) = kernel.shape[:2]
	# allocate memory for the output image, taking care to
	# "pad" the borders of the input image so the spatial
	# size (i.e., width and height) are not reduced
	pad = (kW - 1) // 2
	# image = cv2.copyMakeBorder(image, pad, pad, pad, pad,
	# 	cv2.BORDER_REPLICATE)
	image = add_border(image, kernel)
	output = np.zeros((iH, iW), dtype="float32")
	
    # loop over the input image, "sliding" the kernel across
	# each (x, y)-coordinate from left-to-right and top to
	# bottom
	for y in np.arange(pad, iH + pad):
		for x in np.arange(pad, iW + pad):
			# extract the ROI of the image by extracting the
			# *center* region of the current (x, y)-coordinates
			# dimensions
			roi = image[y - pad:y + pad + 1, x - pad:x + pad + 1]
			# perform the actual convolution by taking the
			# element-wise multiplicate between the ROI and
			# the kernel, then summing the matrix
			k = (roi * kernel).sum()
			# store the convolved value in the output (x,y)-
			# coordinate of the output image
			output[y - pad, x - pad] = k
			
    # rescale the output image to be in the range [0, 255]
	output = rescale_intensity(output, in_range=(0, 255))
	output = (output * 255).astype("uint8")
	# return the output image
	return output


def median_filter(image, kernel): # code from https://pyimagesearch.com/2016/07/25/convolutions-with-opencv-and-python/
	# grab the spatial dimensions of the image, along with
	# the spatial dimensions of the kernel
	(iH, iW) = image.shape[:2]
	(kH, kW) = kernel.shape[:2]
	# allocate memory for the output image, taking care to
	# "pad" the borders of the input image so the spatial
	# size (i.e., width and height) are not reduced
	pad = (kW - 1) // 2
	# image = cv2.copyMakeBorder(image, pad, pad, pad, pad,
	# 	cv2.BORDER_REPLICATE)
	image = add_border(image, kernel)
	output = np.zeros((iH, iW), dtype="float32")
	
    # loop over the input image, "sliding" the kernel across
	# each (x, y)-coordinate from left-to-right and top to
	# bottom
	for y in np.arange(pad, iH + pad):
		for x in np.arange(pad, iW + pad):
			# extract the ROI of the image by extracting the
			# *center* region of the current (x, y)-coordinates
			# dimensions
			roi = image[y - pad:y + pad + 1, x - pad:x + pad + 1]
			all_pixels = [0] * 9
			k = 0
			for i in range(3):
				for j in range(3):
					all_pixels[k] = roi[i][j]
					k+=1
			# print(roi)
			# print(all_pixels)
			# perform the actual convolution by taking the
			# element-wise multiplicate between the ROI and
			# the kernel, then summing the matrix
			k = statistics.median(all_pixels)
			# k = (roi * kernel).sum()
			# store the convolved value in the output (x,y)-
			# coordinate of the output image
			output[y - pad, x - pad] = k
			
    # rescale the output image to be in the range [0, 255]
	output = rescale_intensity(output, in_range=(0, 255))
	output = (output * 255).astype("uint8")
	# return the output image
	return output


def mean_filter(image, kernel): # code from https://pyimagesearch.com/2016/07/25/convolutions-with-opencv-and-python/
	# grab the spatial dimensions of the image, along with
	# the spatial dimensions of the kernel
	(iH, iW) = image.shape[:2]
	(kH, kW) = kernel.shape[:2]
	# allocate memory for the output image, taking care to
	# "pad" the borders of the input image so the spatial
	# size (i.e., width and height) are not reduced
	pad = (kW - 1) // 2
	# image = cv2.copyMakeBorder(image, pad, pad, pad, pad,
	# 	cv2.BORDER_REPLICATE)
	image = add_border(image, kernel)
	output = np.zeros((iH, iW), dtype="float32")
	
    # loop over the input image, "sliding" the kernel across
	# each (x, y)-coordinate from left-to-right and top to
	# bottom
	for y in np.arange(pad, iH + pad):
		for x in np.arange(pad, iW + pad):
			# extract the ROI of the image by extracting the
			# *center* region of the current (x, y)-coordinates
			# dimensions
			roi = image[y - pad:y + pad + 1, x - pad:x + pad + 1]
			all_pixels = [0] * 9
			k = 0
			for i in range(3):
				for j in range(3):
					all_pixels[k] = roi[i][j]
					k+=1
			# print(roi)
			# print(all_pixels)
			# perform the actual convolution by taking the
			# get mean of the pixels
			k = sum(all_pixels) / len(all_pixels)
			# k = (roi * kernel).sum()
			# store the convolved value in the output (x,y)-
			# coordinate of the output image
			output[y - pad, x - pad] = k
			
    # rescale the output image to be in the range [0, 255]
	output = rescale_intensity(output, in_range=(0, 255))
	output = (output * 255).astype("uint8")
	# return the output image
	return output


# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
path = "C:\\Users\\dzham\\Desktop\\CompVis25\\HW1\\data\\task2\\sp_image2.jpg" 
ap.add_argument("-i", "--image", required=True, help="path to the input image")
args = vars(ap.parse_args())


#Blur operations:

gaussian = np.array((
	[1/16, 1/8, 1/16],
	[1/8, 1/4, 1/8],
	[1/16, 1/8, 1/16]), dtype="float")
gaussian_large = np.array((
    [1/273, 4/273, 7/273, 4/273, 1/273],
	[4/273, 16/273, 26/273, 16/273, 4/273],
	[7/273, 26/273, 41/273, 26/273, 7/273],
	[4/273, 16/273, 26/273, 16/273, 4/273],
	[1/273, 4/273, 7/273, 4/273, 1/273]), dtype="float")
			
# load the input image and convert it to grayscale
image = cv2.imread(path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gaussian = convolve(gray, gaussian)
cv2.imshow("original", gray)
cv2.imshow("gaussianblurred", gaussian)
cv2.waitKey(0)
cv2.destroyAllWindows()

# save images:
filename = "sp2denoised_gblur.jpg"
cv2.imwrite(filename, gaussian)

#Median operator operations:
kernel = np.array((
	[1, 1, 1],
	[1, 1, 1],
	[1, 1, 1]), dtype="int")
median_denoised = median_filter(gray, kernel)
cv2.imshow("original", gray)
cv2.imshow("median denoised", median_denoised)
cv2.waitKey(0)
cv2.destroyAllWindows()
filename = "sp2denoised_median.jpg"
cv2.imwrite(filename, median_denoised)


kernel = np.array((
	[1, 1, 1],
	[1, 1, 1],
	[1, 1, 1]), dtype="int")
mean_denoised = mean_filter(gray, kernel)
cv2.imshow("original", gray)
cv2.imshow("mean denoised", mean_denoised)
cv2.waitKey(0)
cv2.destroyAllWindows()
filename = "sp2denoised_mean.jpg"
cv2.imwrite(filename, mean_denoised)

