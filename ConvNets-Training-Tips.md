## Setting Up The Data

### Before training

There are three common forms of data preprocessing a data matrix X

1. **Mean subtraction**, which centers the cloud of data around the origin along every dimension
2. **Normalization**, which sets data dimensions to the same scale
3. **PCA and Whitening**, which decorrelates data and make them has unit variance

In practice, PCA/Whitening and normalization are not used with Convolutional Networks. However, it is very important to zero-center the data. Because in principal, the linear transformation performed by PCA can be performed just as well by by the input layer weights of the neural network, so it isn't strictly speaking necessary. And in case of images, the relative scales of pixels are already approximately equal (and in range from 0 to 255), so it is not strictly necessary to perform this additional preprocessing step.

### During training

The most important data processing used in training is batch normalization. It's highly recommended to read the original paper [here](https://arxiv.org/abs/1502.03167).

## References

* [Neural Networks Part 2: Setting up the Data and the Loss](http://cs231n.github.io/neural-networks-2/) from Stanford CS231n course notes
* [Why do ML algorithms work better with uncorrelated data? What happens when we normalize the features?](http://qr.ae/TUGzs5) on Quora by Prasoon Goyal
* [Does Neural Networks based classification need a dimension reduction?](https://stats.stackexchange.com/questions/67986/does-neural-networks-based-classification-need-a-dimension-reduction)
* [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167) by Sergey Ioffe, et al.