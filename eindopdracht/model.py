"""Module eindopdracht for Advanced Datamining.
This module contains multiple activation and loss functions,
as well as the implementation of a multitude of classification and
regression algorithms. In addition, a neural network can be built with
these activation and loss functions and its performance can be optimized
with several techniques, such as batch learning and early stopping. 
This module includes but is not limited to:
- Perceptron
- Linear Regression
- Single Neuron
- Neural Network
- Multinominal Classification
- Optimization Techniques
"""

__author__  = "Dennis Scheper (373689)"
__contact__ = "d.j.scheper@st.hanze.nl"
__date__    = "14/04/2021"
__type__    = "Module"

# IMPORTS
from collections import Counter
from copy import deepcopy
import random
import math
import numpy as np

# FUNCTIONS
## ACTIVATION FUNCTIONS
def binary(a):
    """
    Binary activation function.
    Input: a
    Output: 
        * When a < 0: 0
        * When a > 0: 1
    """
    return 0 if a < 0 else 1


def linear(a):
    """
    Linear activation function.
    Input: a
    Output: a
    """
    return a


def sign(a):
    """
    Signum activation function.
    Input: a
    Output: 
        - When a < 0: -1
        - When a == 0: 0
        - When a > 0:  1
    """
    signum = lambda x: x and (1, -1)[x<0] # Return 0 when x = 0
    return signum(a)


def tanh(a):
    """
    Tanh activation function.
    Input: a
    Output: a range between -1 and 1
    The smaller the input is, the closer the output value will be to -1, 
    whereas the larger the input is, the closer the output will be to 1.
    """
    return math.tanh(a)


def softsign(a):
    """
    Softsign activation function.
    Input: a
    Output: value a ranging between -1 and 1
    The smaller the input is, the closer the output value will be to -1, 
    whereas the larger the input is, the closer the output will be to 1.
    Has a lot of similarities with the tanh() function. The main difference
    is that the softsign is zero-centered.
    """
    return a / (1 + abs(a))


def softmax(a):
    """
    Softmax activation function.
    Input: a
    Output: a probability of a sample with respect to other samples.
    Mostly used in classification problems to find the prediction
    with the highest probability outcome. Outcomes sum up to 1 and 
    cannot be lower than 0.
    """
    return np.exp(a) / np.sum(np.exp(a))


def sigmoid(a):
    """
    Sigmoid activation function.
    Input: a
    Output: a value ranging between 0 and 1
    The smaller the input is, the closer the output will be to 0,
    whereas the larger the input is, the closer the output will be to 1.
    """
    try:
        return 1 / (1 + math.exp(-a))
    except OverflowError:
        return 0


def softplus(a):
    """
    Softplus activation function.
    Input: a
    Output: a range between 0 and infinity.
    Negative values will be set to 0.
    """
    try:
        return np.log(1 + math.exp(a))
    except OverflowError:
        return 0


def relu(a):
    """
    ReLU activation function.
    Input: a
    Output: 
        - if a < 0: 0
        - else: a
    """
    try:
        return max(a, 0)
    except OverflowError:
        return 0

## LOSS FUNCTIONS
def hinge(yhat, y):
    """
    Hinge activation function.
    """
    return max(1 - yhat * y, 0)


def mean_squared_error(yhat, y):
    """
    Measures the averaged squared difference between 
    the estimated value and the actual value.
    """
    return (yhat - y)**2


def mean_absolute_error(yhat, y):
    """
    Measures the absolute difference between the
    estimated value and the actual value.
    """
    return abs(yhat - y)


def pseudo_ln(x, *, e=0.0001):
    """
    """
    return np.log(x) if x >= e else np.log(e) + (x - e) / e


def categorical_crossentropy(yhat, y):
    """
    A loss function only used when a SoftmaxLayer is present.
    Used when there are more than two classes involved while classifying.
    Input:
        yhat: the predicted class label
        y: the actual class label
    """
    return -y * pseudo_ln(yhat)


def binary_crossentropy(yhat, y):
    """
    A loss function only used when a SoftmaxLayer is present.
    Used when there are only two classes involved while classifying.
    Input:
        yhat: the predicted class label
        y: the actual class label
    """
    return -y * pseudo_ln(yhat) - (1 - y) * pseudo_ln(1 - yhat)

## OTHER
def derivative(function, delta=0.001):
    """
    A function that calculates the derivative of a given activation function.
    Input:
        - function: the activation function
        - delta: step size; standard is 0.001
    Output: resulting derivative
    """
    def wrapper_derivative(x, *args):
        """
        Calculates the derivative.
        """
        return (function(x + delta, *args) - function(x - delta, *args)) / (2 * delta)
    
    wrapper_derivative.__name__ = function.__name__ + '’'
    wrapper_derivative.__qualname__ = function.__qualname__ + '’'
    return wrapper_derivative


# CLASSES
class Perceptron():
    """
    The Perceptron is an algorithm for supervised learning.
    
    This class can find the perfect fit based on a given list with
    attributes/features (xs) and a list with actual class labels (ys).
    
    A user can specify the number of runs (epochs) or the Perceptron
    will run until the perfect fit is found.
    """
    
    def __init__(self, dim):
        """
        Constructor.
        Input: 
            - dim: the amount of dimensions.
        Output: -
        """
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
    
    
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        properties = f'Perceptron(dim={self.dim})'
        return properties
    
    
    def predict(self, xs):
        """
        A function that predicts the class label of a given instance (yhat)
        based on the signum function.
        Input: 
            - xs: a list with attributes/features of instances.
        Output:
            - yhat: a list with the predicted class label.
        """
        # Define a signum lambda function
        signum = lambda x: x and (1, -1)[x < 0] # return 0 when x = 0
        # Calculate per instance at once 
        yhats = [signum(self.bias + sum(wi * xi for wi, xi in zip(self.weights, x))) for x in xs]
        # Return the result
        return yhats
    
    
    def partial_fit(self, xs, ys):
        """
        A function that updates the weights and bias on the results gathered from predict().
        Updates the weights and bias only when the predicted label is not equal to the actual label.
        Input:
            - xs: a list with attributes/features of instances.
            - ys: a list with the actual class labels.
        Output: -
        """
        # Calculate the prediction per instance
        yhats = self.predict(xs)
        # Update the bias and weights
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - (yh - y)
            self.weights = [self.weights[d] - (yh - y) * x[d] for d in range(self.dim)]
    
    
    def fit(self, xs, ys, *, epochs=0):
        """
        A function that calls upon the partial_fit function
        for the amount of epochs given or, when no amount of 
        epochs is specified, run until the right fit is found.
        Input: 
            - xs: a list with attributes/features of instances.
            - ys: a list with the actual class labels.
            - epochs: the amount of runs.
        Output: -
        """
        # If epochs is not 0, run the amount given
        if epochs != 0:
            for e in range(epochs):
                self.partial_fit(xs, ys)
        # If epochs is equal to 0, run until the right fit is found
        else:
            correct_fit = False
            while correct_fit != True:
                fit = self.predict(xs)
                self.partial_fit(xs, ys)
                if fit == ys:
                    correct_fit = True
                    
        
class LinearRegression():
    """
    A class that executes linear regression.
    """
    def __init__(self, dim):
        """
        Constructor.
        Input: 
            - dim: the amount of dimensions.
        Output: -
        """
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
        
        
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        properties = f'LineairRegression(dim={self.dim})'
        return properties
    
    
    def predict(self, xs):
        """
        A function that predicts the class of a given instance (yhat).
        Input: 
            - xs: a list with attributes/features of instances.
        Output:
            - yhat: a list with the predicted class value.
        """
        # Calculate per instance at once 
        yhats = [self.bias + sum(wi * xi for wi, xi in zip(self.weights, x)) for x in xs]
        # Return the result
        return yhats
    
    
    def partial_fit(self, xs, ys, *, alpha=0.001):
        """
        A function that updates the weights and bias on the results gathered from predict().
        Updates the weights and bias only when the predicted value is not equal to the actual value.
        Input:
            - xs: a list with attributes/features of instances.
            - ys: a list with the actual class values.
            - alpha: learning rate; 0.001 is standard.
        Output: -
        """
        yhats = self.predict(xs)
        # Update the bias and weights
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - alpha * (yh - y)
            self.weights = [self.weights[d] - alpha * (yh - y) * x[d] for d in range(self.dim)]
    
    
    def fit(self, xs, ys, *, alpha=0.001, epochs=40):
        """
        A function that calls upon the partial_fit function
        for the amount of epochs given.
        Input: 
            - xs: a list with attributes/features of instances.
            - ys: a list with the actual class values.
            - alpha: learning rate; 0.001 is standard.
            - epochs: the amount of runs; 40 is standard.
        Output: -
        """
        # Run for the amount of epochs given
        for e in range(epochs):
            self.partial_fit(xs, ys)   
            
            
class Neuron():
    """
    A class representing a single neuron.
    
    This class can use any activation and loss function.
    """
    
    def __init__(self, dim, *, activation=linear, loss=mean_squared_error):
        """
        Constructor.
        Input: 
            - activation: an activation function; linear is standard.
            - dim: the amount of dimensions.
            - loss: a loss function; mean_squared_error is standard.
        Output: -
        """
        self.activation = activation
        self.dim = dim
        self.loss = loss
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
    
    
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        properties = f'Neuron(dim={self.dim}, activation={self.activation.__name__}, loss={self.loss.__name__})'
        return properties
    
    
    def predict(self, xs):
        """
        A function that predicts the class label of a given instance (yhat)
        based on a specified activation function.
        Input: 
            - xs: a list with attributes/features of instances.
        Output:
            - yhat: a list with the predicted class label.
        """
        yhats = [self.activation(self.bias + sum(wi * xi for wi, xi in zip(self.weights, x))) for x in xs]
        return yhats
    
    
    def partial_fit(self, xs, ys, *, alpha=0.001):
        """
        A function that updates the weights and bias on the results gathered from predict(). Uses
        a derivative calculation based on a given activation and loss function to update weights and
        bias. Updates the weights and bias only when the predicted value is not equal to the actual value.
        Input:
            - xs: a list with attributes/features of instances.
            - ys: a list with the actual class values.
            - alpha: learning rate; 0.001 is standard.
        Output: -
        """
        activation = derivative(self.activation)
        loss = derivative(self.loss)
        yhats = self.predict(xs)
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - alpha * activation(x[0]) * activation(x[1]) * loss(yh, y)
            self.weights = [self.weights[d] - alpha * activation(x[d]) * loss(yh, y) * x[d] for d in range(self.dim)]
    
    
    def fit(self, xs, ys, *, alpha=0.001, epochs=250):
        """
        A function that calls upon the partial_fit function for the amount of epochs given.
        Input: 
            - xs: a list with attributes/features of instances.
            - ys: a list with the actual class values.            
            - alpha: learning rate; 0.001 is standard.
            - epochs: the amount of runs; 250 is standard.
        Output: -
        """
        # Run for the amount of epochs given
        for e in range(epochs):
            self.partial_fit(xs, ys)

            
class Layer():
    """
    A class that defines the basic structure of each Layer in a neural networks.
    """
    # Counts the amount of layers added
    classcounter = Counter()
    
    def __init__(self, outputs, *, name=None, next=None):
        """
        The constructor of the class.
        Input:
            - outputs: output values of the specific layer
            (Optional)
            - name: name of the specific layer
            - next: reference to the next layer
        """
        Layer.classcounter[type(self)] += 1
        if name is None:
            name = f'{type(self).__name__}_{Layer.classcounter[type(self)]}'
        self.inputs = 0
        self.outputs = outputs
        self.name = name
        self.next = next
        
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        text = f'Layer(inputs={self.inputs}, outputs={self.outputs}, name={repr(self.name)})'
        if self.next is not None:
            text += ' + ' + repr(self.next)
        return text
    
    def __add__(self, next):
        """
        A function that, when a next layer is present, sets the
        number of outputs of this layer as the amount of inputs
        for the next layer.
        """
        result = deepcopy(self)
        result.add(deepcopy(next))
        return result
    
    def __getitem__(self, index):
        """
        A function that checks if layer indices are correct.
        Layer indices can be an index or string.
        """
        if index == 0 or index == self.name:
            return self
        if isinstance(index, int):
            if self.next is None:
                raise IndexError('Layer index out of range')
            return self.next[index - 1]
        if isinstance(index, str):
            if self.next is None:
                raise KeyError[index]
            return self.next[index]
        raise TypeError(f'Layer indices must be integers or strings, not {type(index).__name__}')
    
    def add(self, next):
        """
        A function that, when a next layer is present, sets the
        number of outputs of this layer as the amount of inputs
        for the next layer. (Alternative to the __add__() function)
        """
        if self.next is None:
            self.next = next
            next.set_inputs(self.outputs)
        else:
            self.next.add(next)
    
    def set_inputs(self, inputs):
        """
        A function that sets the amount of inputs of a layer.
        """
        self.inputs = inputs

    def __call__(self, xs):
        """
        Function is not implemented.
        """
        raise NotImplementedError('Abstract __call__ method')

        
class InputLayer(Layer):
    """
    The first layer of a neural network. Inherits Layer.
    """
  
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        text = f'InputLayer(outputs={self.outputs}, name={repr(self.name)})'
        if self.next is not None:
            text += ' + ' + repr(self.next)
        return text
    
    def set_input(self, inputs):
        """
        Sets up the amount of inputs. Since this is the input layer,
        the class is not implemented.
        """
        raise NotImplementedError("This function is not implemented!")

    def __call__(self, xs, ys=None, alpha=None):
        """
        Gives output as input to the next layer.
        Input:
            - xs: a list containing attribute values
            (Optional)
            - ys: a list containing the correct class outcomes
            - alpha: learning rate
        Output:
            - yhats: the predicted class outcome
            - ls: the loss valuations
            - gs: 
        """
        yhats, ls, gs = self.next(xs, ys, alpha)
        return yhats, ls, gs

    def predict(self, xs):
        """
        A function that predicts the class of a given instance (yhat).
        Input: 
            - xs: a list with attributes/features of instances.
        Output:
            - yhat: a list with the predicted class value.
        """
        yhats, _, _ = self(xs)
        return yhats
    
    def evaluate(self, xs, ys):
        """
        A function that calculates the mean loss.
        Input:
            - xs: a list with attributes of instances.
            - ys: a list with the actual class outcomes.
        Output:
            - lmeans: the mean loss.
        """
        _, ls, _ = self(xs, ys)
        lmean = sum(ls) / len(ls)
        return lmean

    def partial_fit(self, xs, ys, alpha, batch_size):
        """
        A function that, if wanted, runs minibatches per epoch.
        Otherwise, call perform the neural network on the whole
        trainingset.
        Input:
            - xs: a list of attribute valuations.
            - ys: a list containing the correct class outcomes
            - alpha: learning rate
            - batch_size: determines the size of a minibatch
        Output: the mean loss for each epoch
        """
        # Check whether xs and ys are of equal size
        assert len(xs) == len(ys)
        sum_loss, len_loss = 0, 0
        for iteration in range(0, len(xs), batch_size):
            minibatch = lambda x: x[iteration:iteration + batch_size]
            # Generate minibatches for both xs and ys
            batch_xs, batch_ys = minibatch(xs), minibatch(ys)
            _, ls, _ = self(batch_xs, batch_ys, alpha)
            sum_loss += sum(ls)
            len_loss += len(ls)
        # Return the mean loss
        return sum_loss / len_loss
            

    def fit(self, trn_xs, trn_ys, *, alpha=0.2, epochs=50, batch_size=None, validation_data=None):
        """
        A function that calls upon the partial_fit function for the amount of epochs given.
        Input:
            - trn_xs: a training set of attribute valuations
            - trn_ys: a training set of actual class valuations
            (Optional)
            - alpha: learning rate, default is set at 0.2
            - epochs: the amount of runs, default is set at 50
            - batch_size: determines the size of a minibatch,
                          default is equal to the size of trn_xs
            - validation_data: a tuple containing a validation set, must be two long
        Output:
            - history: a dataframe containing the status of the mean loss for each epoch;
                       'loss' is training mean loss, 'val_loss' is validation mean loss, if given 
        """
        history = {'loss': []}
        if validation_data is not None:
            history = {**history, 'val_loss': []}
        if batch_size is None:
            # If no batch size is given, set to the length of trn_xs
            # so that no minibatches are generated
            batch_size = len(trn_xs)
        for epoch in range(epochs):
            # Combine both lists and unzip them again as their order has been shuffled
            combined = list(zip(trn_xs, trn_ys))
            random.shuffle(combined)
            trn_xs[:], trn_ys[:] = zip(*combined)
            # Train and evaluate on the training data
            history['loss'].append(self.partial_fit(trn_xs, trn_ys, 
                                                    alpha=alpha, batch_size=batch_size))
            if validation_data is not None and isinstance(validation_data, tuple) and len(validation_data) == 2:
                # Only evaluate on validation data
                history['val_loss'].append(self.evaluate(validation_data[0], validation_data[1]))
        return history
    
    
class DenseLayer(Layer):
    """
    The first hidden layer of a neural network. Inherits Layer.
    Initializes and updates weights and biases.
    """
    
    def __init__(self, outputs, *, name=None, next=None):
        """
        The constructor of the class. Initializes the amount
        of weights and biases based on the number of outputs.
        Input:
            - outputs: output values of the specific layer
            (Optional)
            - name: name of the specific layer
            - next: reference to the next layer
        """
        super().__init__(outputs, name=name, next=next)
        # One bias per input
        self.bias = [0.0 for o in range(self.outputs)]
        # Empty list that will be filled later on; one per input
        self.weights = [[] for o in range(self.outputs)]
    
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        text = f'DenseLayer(inputs={self.inputs}, outputs={self.outputs}, name={repr(self.name)})'
        if self.next is not None:
            text += ' + ' + repr(self.next)
        return text
     
    def set_inputs(self, inputs):
        """
        Sets the inputs for the next layer.
        Gives the weights an initial value
        between a certain spread.
        Input:
            - Inputs: the inputs for the next layer
        """
        super().set_inputs(inputs)
        # Initiate a spread that can be used later on
        spread = math.sqrt(6 / (self.inputs + self.outputs))
        self.weights = [[random.uniform(-spread, spread) for i in range(self.inputs)] for o in range(self.outputs)]

    def __call__(self, xs, ys=None, alpha=None):
        """
        A function that updates the biases and weights and
        gives the result to the next layer.
        If alpha is given, calculate the gs for backward
        propagation.
        Input:
            - xs: a list containing attribute values
            (Optional)
            - ys: a list containing the correct class outcomes
            - alpha: the learning rate
        Output:
            - yhats: a list containing the predicted class outcome
            - ls: a list containing each loss per instance
            - gs: a list containing the results of backward-propogation
        """
        gs = None
        aa = [[self.bias[o] + sum(self.weights[o][i] * x[i] for i in range(self.inputs)) for o in range(self.outputs)] for x in xs]
        yhats, ls, qs = self.next(aa, ys, alpha)
        if alpha is not None:
            for q, x in zip(qs, xs):
                for o in range(self.outputs):
                    factor = alpha / len(xs) * q[o]
                    self.bias[o] -= factor
                    for i in range(self.inputs):
                        self.weights[o][i] -= factor * x[i]
            gs = [[sum(self.weights[o][i] * q[o] for o in range(self.outputs)) for i in range(self.inputs)] for q in qs]
        return yhats, ls, gs
    
    
class ActivationLayer(Layer):
    """
    Follows after a DenseLayer. Part of the hidden layer.
    Performs a given activation function. Inherits Layer.
    """
    
    def __init__(self, outputs, *, activation=linear, name=None, next=None):
        """
        The constructor of the class. Sets the activation and the derivative
        of that function for later usage in backward-propagation.
        Input:
            - outputs: output values of the specific layer
            (Optional)
            - activation: the activation function, default is linear
            - name: name of the specific layer
            - next: reference to the next layer
        """
        super().__init__(outputs, name=name, next=next)
        self.activation = activation
        self.activation_derivative = derivative(activation)
    
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        text = f'ActivationLayer(inputs={self.inputs}, outputs={self.outputs}, activation={self.activation.__name__}, name={repr(self.name)})'
        if self.next is not None:
            text += ' + ' + repr(self.next)
        return text

    def __call__(self, xs, ys=None, alpha=None):
        """
        A function that performs a given activation function
        and gives the result to the next layer.
        If alpha is given, calculate the gs for backward
        propagation.
        Input:
            - xs: a list containing attribute values
            (Optional)
            - ys: a list containing the correct class outcomes
            - alpha: the learning rate
        Output:
            - yhats: a list containing the predicted class outcome
            - ls: a list containing each loss per instance
            - gs: a list containing the results of backward-propogation
        """
        gs = None
        hh = [[self.activation(x[o]) for o in range(self.outputs)] for x in xs]
        yhats, ls, qs = self.next(hh, ys, alpha)
        if alpha is not None:
            gs = [[q[o] * self.activation_derivative(x[o]) for o in range(self.outputs)] for x, q in zip(xs, qs)]
        return yhats, ls, gs

    
class SoftmaxLayer(Layer):
    """
    Alternative ActivationLayer. Is used in neural networks
    that perform classification. Inherits Layer.
    """
    
    def __init__(self, outputs, *, name=None, next=None):
        """
        The constructor of the class. 
        Input:
            - outputs: output values of the specific layer
            (Optional)
            - name: name of the specific layer
            - next: reference to the next layer
        """
        super().__init__(outputs, name=name, next=next)
    
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        text = f'SoftmaxLayer(inputs={self.inputs}, outputs={self.outputs}, name={repr(self.name)})'
        if self.next is not None:
            text += ' + ' + repr(self.next)
        return text
    
    def __call__(self, xs, ys=None, alpha=None):
        """
        A function performs the Softmax activation function
        and gives the result to the next layer.
        If alpha is given, calculate the gs for backward
        propagation.
        Input:
            - xs: a list containing attribute values
            (Optional)
            - ys: a list containing the correct class outcomes
            - alpha: the learning rate
        Output:
            - yhats: a list containing the predicted class outcome
            - ls: a list containing each loss per instance
            - gs: a list containing the results of backward-propogation
        """
        expx = [[math.exp(x[o] - max(x)) for o in range(self.outputs)] for x in xs]
        hh = [[e[o] / sum(e) for o in range(self.outputs)] for e in expx]
        gs = None
        yhats, ls, qs = self.next(hh, ys, alpha)
        if alpha is not None:
            gs = [[sum(q[o] * h[o] * ((i==o) - h[i]) for o in range(self.outputs)) for i in range(self.inputs)] for h, q in zip(hh, qs)]
        return yhats, ls, gs

    
class LossLayer(Layer):
    """
    The last layer of a neural network. Inherits Layer.
    Calculates the loss per instance.
    """
    
    def __init__(self, loss=mean_squared_error, *, name=None):
        """
        The constructor of the class. Sets the loss and the derivative
        of that function for later usage in backward-propagation.
        Input:
            - outputs: output values of the specific layer
            (Optional)
            - loss: the loss function, default is mean_squared_error
            - name: name of the specific layer
            - next: reference to the next layer
        """
        super().__init__(0, name=name)
        self.loss = loss
        self.loss_derivative = derivative(loss)
        
    def __repr__(self):
        """
        Prints a representation of a class object as string.
        """
        text = f'LossLayer(inputs={self.inputs}, loss={self.loss.__name__}, name={repr(self.name)})'
        if self.next is not None:
            text += ' + ' + repr(self.next)
        return text
    
    def add(self, next):
        """
        This function is not implemented (no more next layers).
        """
        raise NotImplementedError("This function is not implemented!")
    
    def __call__(self, xs, ys=None, alpha=None):
        """
        A function calculates the loss function.
        If alpha is given, calculate the gs for backward
        propagation.
        Input:
            - xs: a list containing attribute values
            (Optional)
            - ys: a list containing the correct class outcomes
            - alpha: the learning rate
        Output:
            - yhats: a list containing the predicted class outcome
            - ls: a list containing each loss per instance
            - gs: a list containing the results of backward-propogation
        """
        yhats = xs
        ls, gs = None, None
        if ys is not None:
            ls = [sum(self.loss(yhat[i], y[i]) for i in range(self.inputs)) for yhat, y in zip(yhats, ys)]
            if alpha is not None:
                gs = [[self.loss_derivative(yhat[i], y[i]) for i in range(self.inputs)] for yhat, y in zip(yhats, ys)]
        return yhats, ls, gs
