
Crowd Detection - v1 2026-03-09 10:07pm
==============================

This dataset was exported via roboflow.com on March 9, 2026 at 4:44 PM GMT

Roboflow is an end-to-end computer vision platform that helps you
* collaborate with your team on computer vision projects
* collect & organize images
* understand and search unstructured image data
* annotate, and create datasets
* export, train, and deploy computer vision models
* use active learning to improve your dataset over time

For state of the art Computer Vision training notebooks you can use with this dataset,
visit https://github.com/roboflow/notebooks

To find over 100k other datasets and pre-trained models, visit https://universe.roboflow.com

The dataset includes 10440 images.
Bounding-Box are annotated in YOLO v5 PyTorch format.

The following pre-processing was applied to each image:
* Auto-orientation of pixel data (with EXIF-orientation stripping)
* Resize to 640x640 (Stretch)

The following augmentation was applied to create 2 versions of each source image:
* 50% probability of horizontal flip
* Equal probability of one of the following 90-degree rotations: none
* Randomly crop between 0 and 20 percent of the image
* Random rotation of between -15 and +15 degrees
* Salt and pepper noise was applied to 5 percent of pixels


