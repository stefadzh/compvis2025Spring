Task 1:
To run, simply alter the path to the image in line 19 if needed and run python task1.py. Press any key to click through the images displayed, then you can view the graphs and the final result.
The intermediate and resulting images are also saved to the output folder.
This task required applying morphological operations to separate and fill the shapes. First, I used the morphological operator opening on the image to take out background noise that was being counted as a shape. 
Then, I used closing to fill in the Chex squares so that they became solid squares. Lastly, I used opening again to reduce the size of the shapes and create enough separation between all of them for them to be counted as separate regions.
Then, the ratio between the major and minor axes was calculated, with the cashews having a larger ratio due to their elongated shape. I used the historgram of ratios to determine a threshhold that would separate the cashews and Chex squares. 
Lastly, they were counted and points were placed on the original image showing which object was which type. 
The resources I used were:
https://medium.com/hackernoon/an-introduction-to-morphological-operations-for-digital-image-text-classification-79cb14bab2d7, for understanding morphological operators
https://scikit-image.org/, for scikit documentation and functions
For opening in python: https://www.geeksforgeeks.org/python-morphological-operations-in-image-processing-opening-set-1/
Opening/closing: https://www.mathworks.com/help/images/use-morphological-opening-to-extract-large-image-features.html 
Saving images: https://www.geeksforgeeks.org/python-opencv-cv2-imwrite-method/
Using savefig: https://www.geeksforgeeks.org/matplotlib-pyplot-savefig-in-python/

Task 2:
To run, simply alter the path to the image in line 18 if needed and run python task2.py. Press any key to click through the images displayed, then you can view the graphs and the final result.
The intermediate and resulting images are also saved to the output folder.
The morphological operations used in this task were: Opening to separate the regions and eliminate background noise. Then, filling to fill in the cheerios to make them each one solid region.
Lastly, opening and eroding is applied to separate the regions further so they will be counted as different regions. 
After that, area of the region could be used to distinguish between the Chex and the cheerios, so features[i, 0] was set to properties[i].area.
The second feature was used to distinguish between red and blue cheerios, so it was set to the mean hue of the region, calculated by taking a mask of each region and its average hue. 
Lastly, the objects were divided first by area, then by color to split them into Chex, red cheerios, and blue cheerios. Thresholds were determined from the two-feature graph that was outputted.
The resources I used were:
Floodfill image: https://scikit-image.org/docs/0.23.x/auto_examples/segmentation/plot_floodfill.html and code from the assignment instructions
Getting RGB/HSV for region: https://stackoverflow.com/questions/64407611/opencv-python-get-average-rgb-around-point
For scikit: https://scikit-image.org/, https://scikit-image.org/docs/0.24.x/auto_examples/color_exposure/plot_rgb_to_hsv.html

Task 3:
To run, simply alter the path to the image in line 19 if needed and run python task3.py. Press any key to click through the images displayed, then you can view the graphs and the final result.
The intermediate and resulting images are also saved to the output folder.
This task was very similar to task 1, as the ratio of the major and minor axis could be used to distinguish between the long pills and the round pills. 
There were no morphological operations needed, because the background didn't have noise that showed up after the image was binarized/threshholded, and the pills were all separate enough in the original image that they did not need to have their boundaries expanded or reduced by eroding or dilation to have them present as separate regions. 
Hue could have also been used, as the round pills were a pinker color than the oval pills, and morphological operations could have been used to get further separation, but neither were necessary as the simpler method worked, so I did not do anything extra. 
The only feature considered was the ratio of the axes, and the threshold was determined from the histogram. 
The resouces I used were:
https://medium.com/hackernoon/an-introduction-to-morphological-operations-for-digital-image-text-classification-79cb14bab2d7
Code from task 1 