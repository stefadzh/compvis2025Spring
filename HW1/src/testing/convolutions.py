import PIL
from PIL import Image
from pylab import *
import cv2
from skimage.exposure import rescale_intensity
import numpy as np
import argparse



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
	image = cv2.copyMakeBorder(image, pad, pad, pad, pad,
		cv2.BORDER_REPLICATE)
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

print("line 46")
# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
path = "C:\\Users\\dzham\\Desktop\\CompVis25\\HW1\\data\\task1\\1.jpg" 
ap.add_argument("-i", "--image", required=True, help="path to the input image")
args = vars(ap.parse_args())
print("line 52")

# construct average blurring kernels used to smooth an image
smallBlur = np.ones((7, 7), dtype="float") * (1.0 / (7 * 7))
largeBlur = np.ones((21, 21), dtype="float") * (1.0 / (21 * 21))
# construct a sharpening filter
sharpen = np.array((
	[0, -1, 0],
	[-1, 5, -1],
	[0, -1, 0]), dtype="int")
			
# load the input image and convert it to grayscale
image = cv2.imread(path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

	# apply the kernel to the grayscale image using both
	# our custom `convole` function and OpenCV's `filter2D`
	# function
print("[INFO] applying {} kernel".format("sharpen"))
convoleOutput = convolve(gray, sharpen)
opencvOutput = cv2.filter2D(gray, -1, sharpen)
# show the output images
cv2.imshow("original", gray)
cv2.imshow("{} - convole".format("sharpen"), convoleOutput)
cv2.imshow("{} - opencv".format("sharpen"), opencvOutput)
cv2.waitKey(0)
cv2.destroyAllWindows()

filename = "sharpened_1.jpg"
cv2.imwrite(filename, convoleOutput)


# # loop over the kernels
# for (kernelName, kernel) in kernelBank: