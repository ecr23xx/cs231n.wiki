## Setting Up The Data

### Preprocessing

There are three common forms of data preprocessing a data matrix X

1. **Mean subtraction**, which centers the cloud of data around the origin along every dimension
2. **Normalization**, which sets data dimensions to the same scale
3. **PCA and Whitening**, which decorrelates data and make them has unit variance

In practice, PCA/Whitening and normalization are not used with Convolutional Networks. However, it is very important to zero-center the data. Because in principal, the linear transformation performed by PCA can be performed just as well by by the input layer weights of the neural network, so it isn't strictly speaking necessary. And in case of images, the relative scales of pixels are already approximately equal (and in range from 0 to 255), so it is not strictly necessary to perform this additional preprocessing step.

### Batch Normalization

The most important data processing used in training is batch normalization. It's highly recommended to read the original paper [here](https://arxiv.org/abs/1502.03167). The motivation of BN is called internal covariate shift. In human's words, data distribution will change during training, while we want to control the distribution more "normal" or "Gaussian", which could release some the weights initialization's efforts. So the straightforward way is to "make it normal".

In the implementation, applying this technique usually amounts to insert the BN layer immediately after FC layers. [Here](http://ecr23.me/vision/bn/) is a another blog I wrote that introduces BN. You can read it if you're not very familiar with the details of it.

In a nutshell, what we need to remember is that:

1. BN is a very useful tool and could be applied to your ConvNets in most of the times. Based on my own experiences, BN usually will increase accuracy around 2%-3%.
2. BN computes running mean and variance during training, which are used in inference time. And during inference time, mean and variance for test batch **will NOT** be computed.
3. BN is sensitive to small batch size because if the batch size is small, sample mean may contain a lot of noise. So try to enlarge the batch size, or try alternatives like layer normalization.

## References

* [Neural Networks Part 2: Setting up the Data and the Loss](http://cs231n.github.io/neural-networks-2/) from Stanford CS231n course notes
* [Why do ML algorithms work better with uncorrelated data? What happens when we normalize the features?](http://qr.ae/TUGzs5) on Quora by Prasoon Goyal
* [Does Neural Networks based classification need a dimension reduction?](https://stats.stackexchange.com/questions/67986/does-neural-networks-based-classification-need-a-dimension-reduction)
* [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167) by Sergey Ioffe, et al.
* [Batch Normalization](http://ecr23.me/vision/bn/) by Ecr23 from his blog