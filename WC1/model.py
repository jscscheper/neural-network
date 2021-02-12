import math

class Perceptron():
    
    def __init__(self, dim):
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
    
    
    def __repr__(self):
        text = f'Perceptron(dim={self.dim})'
        return text
    
    
    def predict(self, xs):
        # Define a signum function
        signum = lambda x: x and (1, -1)[x < 0] # return 0 when x = 0
        # Calculate per instance at once 
        yhats = [signum(self.bias + sum(wi * xi for wi, xi in zip(self.weights, x))) for x in xs]
        
        return yhats
    
    
    def partial_fit(self, xs, ys):
        # Calculate the prediction per instance
        yhats = self.predict(xs)
        # Update the bias and weights
        for x, y, yh in zip(xs, ys, yhats):
            self.bias = self.bias - (yh - y)
            self.weights = [self.weights[d] - (yh - y) * x[d] for d in range(self.dim)]
    
    def fit(self, xs, ys, *, epochs=0):
        return null
    

class LinearRegression():
    
    def __init__(self, dim):
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
        
        
    def __repr__(self):
        text = f'LinearRegression(dim={self.dim})'
        return text
    
    
    def predict(self, xs):
        return null
    
    
    def partial_fit(self, xs, ys, alpha=0.001):
        return null
    
    
    def fit(self, xs, ys, *, alpha=0.001, epochs=40):
        return null