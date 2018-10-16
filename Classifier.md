## kNN classifier

### Decision boundary
**kNN is not a linear classifier**. Decision boundaries of kNN are composed of different pieces of lines like shown below. Stated in a more formal way, different data will fall in different regions, and these regions can't be separated by a hyperplane.

![](http://cs231n.github.io/assets/knn.jpeg)

### L1 v.s. L2
In particular, the L2 distance is much more unforgiving than the L1 distance when it comes to differences between two vectors. That is, the L2 distance prefers many medium disagreements to one big one. L1 and L2 distances (or equivalently the L1/L2 norms of the differences between a pair of images) are the most commonly used special cases of a p-norm

![](http://wx2.sinaimg.cn/large/0060lm7Tly1fw6p5twj4vj30xk0h3tek.jpg)

### Cross validation
For example, in 5-fold cross-validation, we would split the training data into 5 equal folds, use 4 of them for training, and 1 for validation. We would then iterate over which fold is the validation fold, evaluate the performance, and finally average the performance across the different folds

### Advice on applying kNN
1. Use kNN as baseline instead of real application
2. Preprocess your data: Normalize the features in your data (e.g. one pixel in images) to have zero mean and unit variance
3. If your data is very high-dimensional, consider using a dimensional reduction technique such as PCA
4. Split your training data randomly into train/val splits. As a rule of thumb, between 70-90% of your data usually goes to the train split.
5. If your kNN classifier is running too long, consider using an Approximate Nearest Neighbor library (e.g. FLANN) to accelerate the retrieval (at cost of some accuracy).

### References
* [Nearest Neighbor Classifier](http://cs231n.github.io/classification/) from Stanford CS231n course notes
* [Discussions about L1 distance](https://www.reddit.com/r/cs231n/comments/8yntcj/c231n_2018_assignment_1_inline_question_2_help/) on Reddit
* [Rotational Invariance](https://en.wikipedia.org/wiki/Rotational_invariance) on Wikipedia

## Multi-class Support Vector Machine

### Differentiability

the SVM loss function is not strictly speaking differentiable at hinge point, where `s_j - s_{y_i} = delta`. When loss is around this point, the analytic gradient will approach infinity from both sides while the numerical gradient is zero. If we change the margin to a very big value, the gradient check will fail less.

![](http://cs231n.github.io/assets/svmbowl.png)

## Softmax

### Cross-Entropy

* Information: `I(x) = log(1/p(x))`. The more possible is something, the less information it contains
* Entropy: `E(x) = sum(p(x) * I(x))`. The randomness of a system. The entropy is large if many impossible things happen, which indicates this system is random.
* Cross Entropy: `H(p,q) = sum(p * I(q))`. It measures how can prediction distribution `q` fits in ground truth distribution `p`. If `p` and `q` is the same, then cross entropy is minimum.

### References

* [如何通俗的解释交叉熵与相对熵？](https://www.zhihu.com/question/41252833/answer/108777563) from Zhihu.com, by Noriko Oshima