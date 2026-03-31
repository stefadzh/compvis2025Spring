# Computer Vision Course (CSE 40535/60535)
# University of Notre Dame
# ___________________________________________
# Andrey Kuehlkamp, Adam Czajka, November 2017

import cv2
import os
import sys
# print(sys.executable)
import numpy as np
import sklearn
from sklearn import svm
from keras.applications.vgg16 import VGG16
from keras.models import Model
from resnet_helper import *
from vgg_helper import *

# *** TASK 2:
# layer of the VGG features that will be used
cnn_codes = 'fc1'
clf = None

# an instance of VGG16: we need it to extract features (below)
model = VGG16(weights='imagenet')
# an alternative model, to extract features from the specified layer
# note that we could extract from any VGG16 layer, by name
features_model = Model(inputs=model.input, outputs=model.get_layer(cnn_codes).output)

# *** TASK 1 and TASK 3:
# we are going to use this list to restrict the objects our classifier will recognize
my_object_list = ['camera','scissors','dollar_bill']

def classify_svm(img):
    features = extract_vgg_features(img)
    print("Extracted VGG features:", features)
    preds = clf.predict_proba(features) #todo: get top3 
    top_pred = np.argsort(preds[0])[::-1]

    top_classes = []
    top_probabilities = []
    seen_classes = set()
    for idx in top_pred:
        class_label = labels[idx]
        if class_label not in seen_classes:
            top_classes.append(class_label)
            top_probabilities.append(preds[0][idx])
            seen_classes.add(class_label)
        if len(top_classes) == 3:
            break
    

    # top_classes = [labels[i] for i in top_pred]
    # top_probabilities = [preds[0][i] for i in top_pred]
    # for i in range(2):
    #     print(preds[0][i])
    print("Raw probabilities:", preds)
    
    # preds = preds.reshape(1, -1)
    # dec_preds = decode_predictions(preds, top=3)
    print("top classes: ", top_classes)
    # show classification result
    font = cv2.FONT_HERSHEY_SIMPLEX
    linepos = [12, 24, 36]
    # cv2.putText(img, '{}'.format(pred), (15, 25), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(len(top_classes)):
        cv2.putText(img, '{}: {:.3f}'.format(top_classes[i], top_probabilities[i]),
                    (10, linepos[i]),
                    font, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
    return img


def extract_vgg_features(img):
    # prepare the image for VGG
    # img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    # img = img[np.newaxis, :, :, :]
    # call feature extraction


    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    # Convert to RGB if the image is in BGR (which OpenCV uses)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Normalize the image
    img = np.expand_dims(img, axis=0)  # Add a batch dimension
    img = preprocess_input(img)

    return features_model.predict(img)

    


def camera_loop():
    print("Press <SPACE> to capture/classify an image, or <Esc> to exit.")
    cap = cv2.VideoCapture(0)
    while (True):
        _, frame = cap.read()

        action = cv2.waitKey(1)

        # img_to_show = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
        # cv2.imshow('camera', img_to_show)


        if action == ord('q') or action == 27:
            break

        # if action == ord('r'):
        #     # resnet prediction
        #     frame = classify_resnet(frame)
        #     cv2.imshow('ResNet', frame)

        # if action == ord('v'):
        #     # vgg prediction
        #     frame = classify_vgg(frame)
        #     cv2.imshow('VGG', frame)

        if action ==ord('s'):

            img_to_show = cv2.resize(frame, (0,0), fx=0.8, fy=0.8)
            frame = classify_svm(frame)
            cv2.imshow('SVM output:', frame)

            # if action == ord(' '):  
            #     svm object detection 

        # frame = classify_svm(frame)
        img_to_show = cv2.resize(frame, (0,0), fx=0.8, fy=0.8)
        cv2.imshow('SVM output..:', img_to_show)

    cap.release()


if __name__ == '__main__':
    vggfile = 'vgg_features_{}.npz'.format(cnn_codes)

    # train the SVM to detect selected objects
    if os.path.exists(vggfile):
        # load pre-extracted features for all objects in Caltech 101
        print('Loading pre-extracted VGG features...')
        npzfile = np.load(vggfile)
        vgg_features = npzfile['vgg_features']
        labels = npzfile['labels']

        # filter out only the desired objects
        valid_indices = [n for n, l in enumerate(labels) if l in my_object_list]
        vgg_features = vgg_features[valid_indices]
        labels = labels[valid_indices]
        print(labels)
    else:
        print("Pre-extracted features not found:", vggfile)
        sys.exit(0)

    # *** TASK 2:
    print("Training SVM ...")

    print("vgg features: ", vgg_features.shape)
    print("labels: ", labels.shape)


    clf = svm.SVC(kernel='linear', probability=True).fit(vgg_features, labels)
    # clf = svm.SVC(kernel='poly', degree=3, probability=True).fit(vgg_features, labels)
    # clf = svm.SVC(kernel='rbf',gamma='auto', probability=True).fit(vgg_features, labels)

    camera_loop()
    cv2.destroyAllWindows()
