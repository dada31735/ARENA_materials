# A linear relation is one that has a constant rate of change example y=3x
# thus y=x^2 is non linear

# linear regression uses observed pairs of data (x,y) to estimate what y or x
# might be when given a new x or y without knowing the other part of the pair

# so linear regression uses a relationship in the form of y = mx + b so regardless
# what data we give it the relation must follow a straight line.
# Thus, linear regression cant represent a relationship like y = x^2

# thats where neural networks and machine learning comme in
# in machine learning we can use things like relu and other activation
# functions to introduce non linearity allowing them to learn nonlinear relations

# heres the intuition and use of neural networks
# assume we're given a set of data where we have a bunch of inputs and their outputs
# we dont know the function tying them together
# we want to find that relation.
# we can start by considering the function of the form
# y = ax^2 + bx + c
# here a adjusts the curvature
# b adjusts the linear component
# c adjusts the constant

# Suppose we have five data points, and we want our model (f(x)=ax^2+bx+c)
# to predict them as accurately as possible.
# well we would literally just do trial and error until we find the values
# of a, b and c that reach them all

# now lets say we guess some random values for a, b and c such that we get the output
# 16 but the actual output is 9 for some x how do we measure how far off we we're
# the squared error ! (16-9)^2

# the only reason we square the difference is so that when we add the total error
# over various datasets the negatives and positives dont cancel out

# ReLU: Primarily useful in hidden layers because it is computationally simple and
# maintains strong gradients for positive inputs.
# Sigmoid: Useful for binary classification outputs because it converts a value into
# something interpretable as a probability.
