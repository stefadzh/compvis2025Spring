import PIL
from PIL import Image
from pylab import *

# read image to array
path = "C:\\Users\\dzham\\Desktop\\CompVis25\\HW1\\data\\task1\\1.jpg" 
relativePath = "HW1\data\task1\1.jpg"
im = array(Image.open(path))

# plot the image
imshow(im)

# some points
x = [100,100,400,400]
y = [200,500,200,500] 

# plot the points with red star-markers
plot(x,y,'r*')

# line plot connecting the first two points
plot(x[:2],y[:2])

# add title and show the plot
title('Plotting: "1.jpg"')
show()