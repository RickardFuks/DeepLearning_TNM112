import numpy as np
from scipy import signal
import skimage
import data_generator

# Different activations functions
# Different activation functions
def activation(x, activation):

    # Specify the different activation functions
    # 'activation' could be: 'linear', 'relu', 'sigmoid', or 'softmax'

    if activation == 'linear':
        # Return the input unchanged
        return x

    elif activation == 'relu':
        # Replace negative values with zero
        return np.maximum(0, x)

    elif activation == 'sigmoid':
        # Map each value to the interval (0, 1)
        return 1 / (1 + np.exp(-x))

    elif activation == 'softmax':
        # Subtract maximum for numerical stability
        e = np.exp(x - np.max(x))

        # Normalize into a probability distribution
        return e / np.sum(e)

    else:
        raise Exception("Activation function is not valid", activation)
# 2D convolutional layer
# 2D convolutional layer
def conv2d_layer(h,     # Activations, shape = [CI, H, W]
                 W,     # Conv. kernels, shape = [CO, CI, KH, KW]
                 b,     # Bias vector
                 act    # Activation function
):

    # 1. Specify the number of input and output channels
    CI = h.shape[0]
    CO = W.shape[0]

    # Specify the dimensions of the output
    height = h.shape[1]
    width = h.shape[2]

    # Initialize the output array
    ho = np.zeros((CO, height, width))

    # 2. Setup a nested loop over the number of output channels
    #    and the number of input channels
    for i in range(CO):
        for j in range(CI):

            # 3. Get the kernel mapping between channels i and j
            kernel = W[i, j]

            # 4. Flip the kernel horizontally and vertically
            #    We want to perform cross-correlation, not convolution
            kernel = np.flipud(np.fliplr(kernel))

            # 5. Run convolution
            convolution = signal.convolve2d(
                h[j], kernel, mode='same'
            )

            # 6. Sum convolutions over input channels
            ho[i] += convolution

        # 7. Finally, add the bias and apply activation function
        ho[i] += b[i]

    return activation(ho, act)


# 2D max pooling layer
def pool2d_layer(h):  # activations from conv layer, shape = [height, width, channels]
    # TODO: implement the pooling operation
    # 1. Specify the height and width of the output 
    
    sy, sx = h.shape[1] // 2, h.shape[2] //2 #whole value divition with two 
    
    # 2. Specify array to store output
    ho = np.zeros((h.shape[0], sy, sx)) #create an empty output matrix with same amount of channels but hafed in hight and width to store the output

    # 3. Perform pooling for each channel.
    #    You can, e.g., look at the measure.block_reduce() function
    #    in the skimage library
    # 3. Perform pooling for each channel.
    for i in range(h.shape[0]):
        ho[i] = skimage.measure.block_reduce(
            h[i, :sy*2, :sx*2], #input channels
            block_size=(2, 2), #seperates the picture in 2x2
            func=np.max # max value of each block
        )
    return ho


# Flattening layer
def flatten_layer(h): # activations from conv/pool layer, shape = [height, width, channels]
    
    # TODO: Flatten the array to a vector output.
    # You can, e.g., look at the np.ndarray.flatten() function

    return h.flatten()

    
# Dense (fully-connected) layer
def dense_layer(h,   # Activations from previous layer
                W,   # Weight matrix
                b,   # Bias vector
                act  # Activation function
):
    
    # TODO: implement the dense layer.
    # You can use the code from your implementation
    # in Lab 1. Make sure that the h vector is a [Kx1] array.
    
    ho= W @ h +b

    return activation(ho, act)
    
#---------------------------------
# Our own implementation of a CNN
#---------------------------------
class CNN:
    def __init__(
        self,
        dataset,         # DataGenerator
        verbose=True     # For printing info messages
    ):
        self.verbose = verbose
        self.dataset = dataset

    # Set up the CNN from provided weights
    def setup_model(
        self,
        W,                   # List of weight matrices
        b,                   # List of bias vectors
        lname,               # List of layer names
        activation='relu'    # Activation function of layers
    ):
        self.activation = activation
        self.lname = lname

        self.W = W
        self.b = b

        # TODO: specify the total number of weights in the model
        #       (convolutional kernels, weight matrices, and bias vectors)
            # Total number of trainable weights

              
        self.N = 0

        for l in range(len(self.lname)):

            if W[l] is not None:
                self.N += W[l].size

            if b[l] is not None:
                self.N += b[l].size

        print('Number of model weights: ', self.N)
    
    # Feedforward through the CNN of one single image
    def feedforward_sample(self, h):

        # Loop over all the model layers
        for l in range(len(self.lname)):
            act = self.activation
            
            if self.lname[l] == 'conv':
                h = conv2d_layer(h, self.W[l], self.b[l], act)
            elif self.lname[l] == 'pool':
                h = pool2d_layer(h)
            elif self.lname[l] == 'flatten':
                h = flatten_layer(h)
            elif self.lname[l] == 'dense':
                if l==(len(self.lname)-1):
                    act = 'softmax'
                h = dense_layer(h, self.W[l], self.b[l], act)
        return h

    # Feedforward through the CNN of a dataset
    def feedforward(self, x):
        # Output array
        y = np.zeros((x.shape[0],self.dataset.K))

        # Go through each image
        for k in range(x.shape[0]):
            if self.verbose and np.mod(k,1000)==0:
                print('sample %d of %d'%(k,x.shape[0]))

            # Apply layers to image
            y[k,:] = self.feedforward_sample(x[k])   
            
        return y

    # Measure performance of model
    def evaluate(self):
        print('Model performance:')

        # TODO: formulate the training loss and accuracy of the CNN.
        # Assume the cross-entropy loss.
        # For the accuracy, you can use the implementation from Lab 1

        # Limit training evaluation to 5000 samples
        x_train = self.dataset.x_train[:5000]
        y_train = self.dataset.y_train[:5000]

        #feedforward
        y_pred = self.feedforward(x_train)

        #cross entropy loss
        correct_probs = y_pred[np.arange(len(y_train)), y_train]
        train_loss = -np.mean(
            np.log(np.clip(correct_probs, 1e-10, 1.0))
        )

        #Accuracy
        predictions = np.argmax(y_pred, axis = 1)
        train_acc = np.mean(predictions == y_train) * 100
        
        print("\tTrain loss:     %0.4f"%train_loss)
        print("\tTrain accuracy: %0.2f"%train_acc)

        # TODO: formulate the test loss and accuracy of the CNN

        x_test = self.dataset.x_test
        y_test = self.dataset.y_test

        #FEedforward
        y_pred = self.feedforward(x_test)

        #cross entropy loss
        correct_probs = y_pred[np.arange(len(y_test)), y_test]
        test_loss = -np.mean(
            np.log(np.clip(correct_probs, 1e-10, 1.0))
        )
        # Accuracy
        predictions = np.argmax(y_pred, axis=1)
        test_acc = np.mean(predictions == y_test) * 100

        print("\tTest loss:      %0.4f"%test_loss)
        print("\tTest accuracy:  %0.2f"%test_acc)
