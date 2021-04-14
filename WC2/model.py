# IMPORTS
import math


# FUNCTIONS
def binary(a):
    """
    """
    return 0 if a < 0 else 1


def linear(a):
    """
    """
    return a


def sign(a):
    """
    """
    signum = lambda x: x and (1, -1)[x<0] # return 0 when x = 0
    return signum(a)


def tanh(a):
    """
    """
    return math.tanh(a)


def hinge(yhat, y):
    return max(1 - yhat * y, 0)


def mean_squared_error(yhat, y):
    """
    """
    return (yhat - y)**2


def mean_absolute_error(yhat, y):
    """
    """
    return abs(yhat - y)


def derivative(function, delta=0.01):
    """
    """
    def wrapper_derivative(x, *args):
        """
        """
        return (function(x + delta, *args) - function(x - delta, *args)) / (2 * delta)
    
    wrapper_derivative.__name__ = function.__name__ + '’'
    wrapper_derivative.__qualname__ = function.__qualname__ + '’'
    return wrapper_derivative


class Neuron():
    
    def __init__(self, dim, *, activation=linear, loss=mean_squared_error):
        """
        """
        self.activation = activation
        self.dim = dim
        self.loss = loss
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
    
    
    def __repr__(self):
        """
        """
        text = f'Neuron(dim={self.dim}, activation={self.activation.__name__}, loss={self.loss.__name__})'
        return text
    
    
    def predict(self, xs):
        """
        """
        yhats = [self.activation(self.bias + sum(wi * xi for wi, xi in zip(self.weights, x))) for x in xs]
        return yhats
    
    
    def partial_fit(self, xs, ys, *, alpha=0.001):
        """
        """
        activation = derivative(self.activation)
        loss = derivative(self.loss)
        yhats = self.predict(xs)
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - alpha * activation(x[0]) * activation(x[1]) * loss(yh, y)
            self.weights = [self.weights[d] - alpha * activation(x[d]) * loss(yh, y) * x[d] for d in range(self.dim)]
    
    
    def fit(self, xs, ys, *, alpha=0.001, epochs=200):
        """
        """
        for _ in range(epochs):
            self.partial_fit(xs, ys)     

    
class Perceptron():
    
    def __init__(self, dim):
        """
        """
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
    
    
    def __repr__(self):
        """
        """
        text = f'Perceptron(dim={self.dim})'
        return text
    
    
    def predict(self, xs):
        """
        """
        # Define a signum lambda function
        signum = lambda x: x and (1, -1)[x < 0] # return 0 when x = 0
        # Calculate per instance at once 
        yhats = [signum(self.bias + sum(wi * xi for wi, xi in zip(self.weights, x))) for x in xs]
        # Return the result
        return yhats
    
    
    def partial_fit(self, xs, ys):
        """
        """
        # Calculate the prediction per instance
        yhats = self.predict(xs)
        # Update the bias and weights
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - (yh - y)
            self.weights = [self.weights[d] - (yh - y) * x[d] for d in range(self.dim)]
    
    
    def fit(self, xs, ys, *, epochs=0):
        """
        """
        # If epochs is not 0, run the amount given
        if epochs != 0:
            for i in range(epochs):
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
    """
    def __init__(self, dim):
        """
        """
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
        
        
    def __repr__(self):
        """
        """
        text = f'LinearRegression(dim={self.dim})'
        return text
    
    
    def predict(self, xs):
        """
        """
        # Calculate per instance at once 
        yhats = [self.bias + sum(wi * xi for wi, xi in zip(self.weights, x)) for x in xs]
        # Return the result
        return yhats
    
    
    def partial_fit(self, xs, ys, alpha=0.001):
        """
        """
        yhats = self.predict(xs)
        # Update the bias and weights
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - alpha * (yh - y)
            self.weights = [self.weights[d] - alpha * (yh - y) * x[d] for d in range(self.dim)]
    
    
    def fit(self, xs, ys, *, alpha=0.001, epochs=40):
        """
        """
        for _ in range(epochs):
            self.partial_fit(xs, ys, alpha)     