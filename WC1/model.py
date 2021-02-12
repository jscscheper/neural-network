class Perceptron():
    
    def __init__(self, dim):
        self.dim = dim
        self.bias = 0.0
        self.weights = [0.0 for d in range(dim)]
    
    
    def __repr__(self):
        text = f'Perceptron(dim={self.dim})'
        return text
    
    
    def predict(self, xs):
        yhats = []
        return yhats
    
    
    def partial_fit(self, xs, ys):
        for x, y in zip(xs, ys):
            ... # Update hier de perceptron met één instance ({x, y})
        return null
    
    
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
    
    
    def fit(self, xs, ys, *, alpha=0.001 epochs=40):
        return null