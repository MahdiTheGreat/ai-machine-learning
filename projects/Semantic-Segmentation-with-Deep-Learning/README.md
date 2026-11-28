# Semantic Segmentation with Deep Learning

6-class aerial land-cover semantic segmentation on high-resolution imagery using deep convolutional architectures.

## Architecture & Methods
- **Models:** Trained U-Net and Encoder-Decoder architectures for pixel-wise semantic labeling across 6 land-cover classes.
- **Mitigating Spatial Bias:** Applied targeted data augmentation strategies (rotations, horizontal/vertical flips, elastic deformations) and balanced class-weighting in loss functions to combat spatial clustering and class imbalance across aerial tiles.
- **Evaluation:** Evaluated per-class Intersection-over-Union (IoU) and mean IoU (mIoU) across validation splits.
