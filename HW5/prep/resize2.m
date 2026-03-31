I = imread('../data/library/1.jpg');
B = imresize(I,0.07);
imwrite(B, '../data/library_resized/1.jpg');
I = imread('../data/library/2.jpg');
B = imresize(I,0.07);
imwrite(B, '../data/library_resized/2.jpg');
I = imread('../data/library/3.jpg');
B = imresize(I,0.07);
imwrite(B, '../data/library_resized/3.jpg');