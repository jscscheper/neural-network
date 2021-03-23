#!/usr/bin/env python3

import matplotlib
from pandas import DataFrame, __version__
print(f'Using pandas version {__version__}')

from numpy import array, __version__
print(f'Using numpy version {__version__}')

from tensorflow import keras, __version__
print(f'Using tensorflow version {__version__}')

import model, data

xs, ys = data.xorproblem()
DataFrame(xs, columns=['x1', 'x2']).assign(y=DataFrame(ys))

my_network = model.InputLayer(2) + model.DenseLayer(2) + model.ActivationLayer(2, activation=model.sign) + model.DenseLayer(1) + model.LossLayer()
my_network[1].bias = [1.0, -1.0]
my_network[1].weights = [[1.0, 1.0], [1.0, 1.0]]
my_network[3].bias = [-1.0]
my_network[3].weights = [[1.0, -1.0]]

yhats = my_network.predict(xs)
print(yhats)
DataFrame(xs, columns=['x1', 'x2']).assign(y=DataFrame(ys), ŷ=DataFrame(yhats))

data.scatter(xs, ys, model=my_network)
print(my_network)

lmean = my_network.evaluate(xs, ys)
print(f'De gemiddelde loss is gelijk aan {lmean:.3f}.')

xs, ys = data.xorproblem(num=200, noise=0.8)
data.scatter(xs, ys)

my_network = model.InputLayer(2, name='Input')
my_network.add(model.DenseLayer(5, name='Dense'))
my_network.add(model.ActivationLayer(5, activation=model.tanh, name='Activation'))
my_network.add(model.DenseLayer(1, name='Output'))
my_network.add(model.LossLayer(name='Loss'))
my_network.fit(xs, ys, alpha=0.2, epochs=250)
data.scatter(xs, ys, model=my_network)
print(my_network)
print(f'- Loss: {my_network.evaluate(xs, ys)}')
