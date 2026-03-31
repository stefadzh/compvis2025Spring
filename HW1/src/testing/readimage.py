# Python program to read image using OpenCV, from geeksforgeeks
 
# importing OpenCV(cv2) module
import cv2
 
# Save image in set directory
# Read RGB image
path = "C:\\Users\\dzham\\Desktop\\CompVis25\\HW1\\data\\task1\\1.jpg" 

img = cv2.imread(path) 
 
# Output img with window name as 'image'
cv2.imshow('image', img) 
 
# Maintain output window until
# user presses a key
cv2.waitKey(0)        
 
# Destroying present windows on screen
cv2.destroyAllWindows() 