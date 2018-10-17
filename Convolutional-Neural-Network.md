In this chapter, I'll introduce the how Convolutional Neural Networks (ConvNet) works, and some general ideas behind it that we can learn from.

## Architecture Design

### Why choose ConvNet over regular NN

Regular NN don’t scale well to full images, or in other words, they don't fit very well for images' structure as images have width, height and channels. For image with size 200x200x3, the neurons will have 120,000 weights. Full connectivity is wasteful and the huge number of parameters would quickly lead to over-fitting.

ConvNets take advantage of the images structure and try to reserve information inside the structure. The layers of a ConvNet have neurons arranged in 3 dimensions: width, height, depth. In short, A ConvNet is made up of layers and every Layer has a simple API: **It transforms an input 3-dimension volume to an output 3-dimension volume**. For back propagation's sake, each layer must be some differentiable function that may or may not have parameters. 

### Convolutional layer

The Convolutional layer is the core building block of a Convolutional Network that does most of the computational heavy lifting. 

**Local connectivity**. Every filter is small spatially (along width and height), but extends through the full depth of the input volume.  As we slide the filter over the width and height of the input volume we will produce a 2-dimensional activation map that gives the responses of that filter at every spatial position. As we saw above it is impractical to connect neurons to all neurons in the previous volume. Instead, we will connect each neuron to only a local region of the input volume. The spatial extent of this connectivity is a hyper-parameter called the receptive field of the neuron (equivalently this is the filter size). Each neuron in the convolutional layer is connected only to a local region in the input volume spatially, but to the full depth (i.e. all color channels).

![](http://cs231n.github.io/assets/cnn/depthcol.jpeg)

**Parameter sharing**. Parameter sharing scheme is used in Convolutional Layers to control the number of parameters. Parameter sharing scheme is used in Convolutional Layers to control the number of parameters. We assume that if one feature is useful to compute at some spatial position (x,y), then it should also be useful to compute at a different position (x2,y2). In other words, denoting a single 2-dimensional slice of depth as a depth slice, and weights for a depth slice are all the same.

## References

* [Convolutional Networks](http://cs231n.github.io/convolutional-networks/) from Stanford CS231n course notes