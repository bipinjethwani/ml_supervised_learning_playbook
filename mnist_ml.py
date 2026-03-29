import numpy as np
from sklearn.datasets import fetch_openml

mnist = fetch_openml('mnist_784', as_frame=False)

# 70000 images, each represented as a 784-dimensional vector (28x28 pixels)

X, y = mnist.data, mnist.target

print(X.shape)  # (70000, 784) 
print(y.shape)  # (70000,)

print(X[0])     # [0. 0. 0. ... 0. 0. 0.]   
print(X[1])     # [0. 0. 0. ... 0. 0. 0.]
print(X[2])     # [0. 0. 0. ... 0. 0. 0.]
print(y[0])     # 5
print(y[1])     # 0
print(y[2])     # 4


# The training set is already shuffled for us, 
# which is good because this guarantees that all cross-validation folds will be similar 
# (we don’t want one fold to be missing some digits)

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]
print(X_train.shape)  # (60000, 784)
print(y_train.shape)  # (60000,)
print(X_test.shape)   # (10000, 784)
print(y_test.shape)   # (10000,)    


y_train_5 = (y_train == '5')  # True for all 5s, False for all other digits
y_test_5 = (y_test == '5')

print(y_train_5)  # [True  False False ...  True   False False]
print(y_test_5)   # [False False False ...  False  True  False]

def print_value_counts(name, values):
    unique, counts = np.unique(values, return_counts=True)
    print(f"{name} value counts:")
    for value, count in zip(unique, counts):
        print(f"  {value}: {count}")


print_value_counts("y_train_5", y_train_5)
print_value_counts("y_test_5", y_test_5)


from sklearn.linear_model import SGDClassifier

sgd_clf = SGDClassifier(random_state=42)
sgd_clf.fit(X_train, y_train_5)

print("SGD Classifier trained on the training set.")
print(sgd_clf.predict([ X[0 ]]))
print(sgd_clf.predict([ X[1 ]]))
print(sgd_clf.predict([ X[2 ]]))



from sklearn.dummy import DummyClassifier

dummy_clf = DummyClassifier()
dummy_clf.fit(X_train, y_train_5)
print(any(dummy_clf.predict(X_train)))  # prints False: no 5s detected


# What any(...) means here:

# any([False, False, False]) -> False
# it would become True only if at least one prediction were True
