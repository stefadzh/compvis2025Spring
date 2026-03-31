Task 1:
Modified this line: destPX = invh * sourcePX; To use the inverse of H and multiply it by sourcePX, instead of multiplying H itself. 
Then modified I_transformed(y_source, x_source,  n) = I(y_dest, x_dest, n); this line to switch the source and the destination pixels so that the transformation is applied to the destination pixels and is saved in the source pixels. 
To run:
In line 7, change the file name to the correct file name as needed. I put the necessary image files into the src folder when running them for ease. 
Modify the output file path if needed in line 74. 
Run the script, then click select when the file explorer pops up to select the correct image. Select 4 corner points (clockwise) around the image, then double click on the last one to save a mask. 
Used https://www.cs.toronto.edu/~guerzhoy/320/lec/warping.pdf slide 31 for information on inverse warping. And https://www.mathworks.com/help/matlab/ref/interp2.html this site before Professor Bharati showed me that interpolating isn't needed.
My output (in "output/building/"): nd_2images_cropped_inverse_warping.png

Task 2:
I added keypoint matching between the 3rd image and the middle image, and stitched the 3rd image onto the middle one after the middle one was stitched onto the left one. 
To run, change file names and paths as needed. To do inverse warping or forward warping confirm/select the image that pops up in file explorer.
Output: nd_3images.png 

Task 3:
The result is deformed because the rightmost image ends up having to be warped a lot for its keypoints to match with the middle image, which is already warped from being matched onto the left image.
Since the leftmost image remains "straight", the images stitched on end up warped because the camera's angle changes and the stitched on images become stretched to try to match the point of view of the original image. 
So, matching everything to the middle image gives a better result because there's not as much room for distortion. But if we were to add more photos on each side then I would expect them to get similarly distorted as the first method for stitching 3 images.   
I added the middle matrix as an identity matrix (tforms(2) = projective2d(eye(3));) and then stitched the left image onto the middle image and the right image onto the middle image. 
Then, I removed this line: % tforms(3).T = tforms(3).T * tforms(2).T; because that would warp the 3rd image to match with the 2nd image, which we don't need since we are matching it onto the middle image anyway now. 
Output images: nd_3images_reordered.png and nd_3images_cropped_inverse_warping.png

Task 4:
Results in output/library. 
To run, switch out file names to: data/library_resized/(1.jpg and 2.jpg and 3.jpg). 
Otherwise run as before, first imageStitching_3images_reordered.m, then inverseWarpingInteractive.m (after changing file name in inversewarping to the new stitched one produced). 