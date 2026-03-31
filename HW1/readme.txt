containing verbose description of the steps required to run your code and other 
observations/comments you may have for your submission. Treat this as a short report. 
Include any links you may have referred to in this document. 

Task 1:
Necessary packages:
Make sure the environment you are working in has PIL, openCV, and numpy installed. 
To run:
Adjust the image file paths at line 85 to lead to the image you would like to sharpen. 
Run the file using the py task1.py -i 1.jpg (replace '1.jpg' with the name of the image file you'd like to run)

Resources used:
Used https://pyimagesearch.com/2016/07/25/convolutions-with-opencv-and-python/ to write the convolve function, 
used the format shown in the tutorial to create kernels and apply them. Modified the rest of the code but the convolve function was basically left the same. 
Used https://homepages.inf.ed.ac.uk/rbf/HIPR2/gsmooth.htm to construct a 5x5 gaussian blur kernel. 
Used code from https://machinelearningknowledge.ai/ways-of-image-subtraction-in-python-with-numpy-opencv-and-pillow-libraries/ for image subtraction/addition/multiplication. 
Used code from https://www.geeksforgeeks.org/python-opencv-cv2-imwrite-method/ for saving images
Used descriptions from https://stackoverflow.com/questions/32454613/python-unsharp-mask for understanding unsharp masking
Used code from https://learnopencv.com/cropping-an-image-using-opencv/ to write the padding function. The function copied the edge rows
around the image and copied them to make an image enlarged by size(kernel)//2. 

Task 2:
Necessary packages:
Make sure the environment you are working in has PIL, openCV, and numpy installed. 
To run:
Adjust the image file paths at line 85 to lead to the image you would like to sharpen. 
Run the file using the py task2.py -i sp_image2.jpg (replace 'sp_image2.jpg' with the name of the image file you'd like to run)

Resources used:
The convolve function, add_border function, gaussian kernel, and all of the operations to read, display, and save images were reused from task1.py. 
The median_filter and mean_filter functions were added using the convolve function with adjustements. 
https://www.w3schools.com/python/ref_stat_median.asp was used for reference on how the statistics package works for the median function. 
Used https://medium.com/@sarves021999/noise-filtering-mean-median-mid-point-filter-72ab3be76da2  for understanding how mean/median filtering works

Analysis - Which method works best for each image and why? 
The gaussian filter worked fairly well for the detector noise images, but it did lower the sharpness/details. Median filtering also gave fair results, 
while mean filtering reduced the details a bit more. Due to the gaussian/detector noise being caused by a random distribution of added values, 
extreme outliers are unlikely, so simply gaussian blurring, mean-filtering, or median-filtering all smooth the image and reduce the appearance of the noise. 

The median filtering worked best by far for the salt-and-pepper images, because taking the median of the kernels would almost always completely eliminate 
the noise, as salt and pepper noise pixels would always be outliers in a region, so they would be removed by the filter. This does lower the sharpness/quality
 some amount, but it is a large improvement over the noisiness of the original. 
The gaussian and mean filters do not work very well at all for the salt and pepper noise, because the outlier pixels remain in the image and are either 
averaged to an entire kernel area, or they are blurred into neighboring pixels. Both retain the discolored pixel values and reduce the image quality, while the median filtering reduces
quality but almost completely removes the noise pixels. 
