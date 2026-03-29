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


import matplotlib.pyplot as plt

def plot_digit(image_data):
    image = image_data.reshape(28, 28)
    plt.imshow(image, cmap="binary")
    plt.axis("off")

some_digit = X[0]
plot_digit(some_digit)
plt.show()


some_digit = X[1]
plot_digit(some_digit)
plt.show()


some_digit = X[2]
plot_digit(some_digit)
plt.show()