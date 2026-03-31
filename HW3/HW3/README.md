- Task 1
to run: python tasks1-3_t1.py
Selected objects:
1. dollar_bill
2. camera
3. scissors
Outputs shown in task1 folder in output
Reference: https://towardsdatascience.com/predict-vs-predict-proba-scikit-learn-bdc45daa5972/#:~:text=The%20predict%20method%20is%20used,falls%20into%20the%20underlying%20classes.

- Task 2
to run: python tasks1-3_t2.py
Change fc1 to fc2 or vise versa to switch the one being used, and in lines 119-121 comment out the two clf's not used and leave linear, poly, or rbf in the code to set it. 
Outputs shown in task2 folder in output. The configuration that worked the best was fc2 with linear kernel. 
The worst performance was fc1 kernel with rbf kernel. The scissors even had the lowest predicted likelihood, when they should have been the most for the image of the scissors. 

This could be due to overfitting when using RBF, or the data being linearly separable and not needing RBF or poly, and the features in fc1 not being as integral for recognizing the images. 


- Task 3
to run: python tasks1-3_t3.py 
The configuration performs reasonably well for dollar bill, with around 10% lower confidence rate (0.79) when trained on more classes than when only trained on 3 (confidence score of 0.9). However, it does not perform as well on cell phone. When only trained on 3, it identifies cell phone with 0.70 confidence, but when trained on 11 classes, cellphone gets 0.266 and revolver gets 0.263, and other classes get below 0.1. This is likely due to the cellphone being a less visually distinct object than dollar bill. Since there are no other objects on the list that could be mistaken for dollar bill, the model still works well at identifying it. However, since the revolver training images could have been similar to the cellphone training images, this causes a loss in accuracy and in confidence of the model when trying to identify the cellphone. The same likely occured for scissors, which were still the top prediction but only with a probability of 0.175. This is likely due to scissors having an irregular shape and other parts of the image input contributing to the probabilities of other classificatons. 


- Task 4s
to run: run python task4.py, after ensuring that all necessary packages are installed and that the cifar-10 dataset is in data. Ensure that the paths to the data folder are correct and work with your folders. 
https://www.tensorflow.org/tutorials/images/cnn#import_tensorflow Used for normalizing images
https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html taken for a tutorial, lots of code taken and adjusted from there (hope that's ok!)
Accuracy of the network on the validation images after training: 41 %
