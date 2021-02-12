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