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
        # Define a signum function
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