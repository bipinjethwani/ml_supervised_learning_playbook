
> The type of output determines whether the problem is classification or regression.

#### Classification → predict a category (discrete label)
#### Regression     → predict a number   (continuous value)

---
```
uv init
uv add scikit-learn matplotlib
```
---

# 🧠 Machine Learning: The Big Picture & SGD

## 🏛️ The Three Pillars of the Algorithm
Every machine learning algorithm breaks down into three parts:
1. **The Model (Architecture):** The math equation making the guess (e.g., `y_hat = w^T * x + b`).
2. **The Loss Function (Scorekeeper):** Measures how "wrong" the guess is (e.g., Mean Squared Error, Log Loss).
3. **The Optimizer (Engine):** Adjusts the weights to make the next guess better (e.g., SGD).

---

## 📉 How SGD Fits In
* **Standard Gradient Descent:** Calculates the error slope using the *entire* dataset before taking a step. Computationally heavy.
* **Stochastic Gradient Descent (SGD):** Estimates the slope using just **one random data point** (or a small batch) at a time. It zig-zags more, but reaches the optimal weights *much* faster.

> **Takeaway:** You don't choose between Linear Regression and SGD. You use a Linear Regression model *optimized by* SGD.

---

## 📦 The `SGDClassifier` Wrapper (Scikit-Learn)
`SGDClassifier` is **not** a new mathematical model. It is a highly efficient memory "wrapper" that applies the SGD optimizer to standard linear models. 

* **Why use it?** It updates weights one point at a time, requiring very little RAM. It is the go-to for massive datasets (Out-of-Core Learning).
* **How it works:** The *Model* (Linear) and *Optimizer* (SGD) are fixed. You swap the *Loss Function* parameter to change the algorithm under the hood:

```mermaid
graph LR
    A[SGDClassifier wrapper] -->|loss='hinge' default| B[Linear SVM]
    A -->|loss='log_loss'| C[Logistic Regression]
    A -->|loss='modified_huber'| D[Robust Smoothed Classifier]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
```


### `SGDClassifier` at a glance

```python
from sklearn.linear_model import SGDClassifier

sgd_clf = SGDClassifier(
    loss="hinge",
    penalty="l2",
    alpha=0.0001,
    learning_rate="optimal",
    max_iter=1000,
    tol=1e-3,
    random_state=42,
)
```

#### Important clarification
`SGDClassifier` does **not** have a `strategy` parameter.

If you are thinking of `strategy=...`, that belongs to `DummyClassifier`.

For `SGDClassifier`, the most "strategy-like" configuration knobs are:

* `loss` → what objective you optimize
* `penalty` → what regularization you use
* `learning_rate` → how the step size changes during training

---

### Core parameters

| Parameter | Meaning | Common values |
|---|---|---|
| `loss` | Which linear model behavior you want | `'hinge'`, `'log_loss'`, `'modified_huber'` |
| `penalty` | Regularization style | `'l2'`, `'l1'`, `'elasticnet'`, `None` |
| `alpha` | Regularization strength | Small positive float |
| `max_iter` | Number of full passes over the training set | `1000` default |
| `tol` | Early stopping tolerance | `1e-3` default |
| `learning_rate` | Learning rate schedule | `'optimal'`, `'constant'`, `'invscaling'`, `'adaptive'`, `'pa1'`, `'pa2'` |
| `eta0` | Initial step size | Used by several schedules |
| `power_t` | Decay exponent | Used by `'invscaling'` |
| `shuffle` | Shuffle each epoch | `True` by default |
| `class_weight` | Reweight classes for imbalance | `None`, `'balanced'` |
| `early_stopping` | Use validation-based stopping | `True` or `False` |
| `average` | Average weights across updates | `True` or `False` |

---

### `loss` options

These are the main `loss` choices in the installed scikit-learn version:

| `loss` | What it behaves like | Notes |
|---|---|---|
| `'hinge'` | Linear SVM | Default |
| `'log_loss'` | Logistic Regression | Gives class probabilities |
| `'modified_huber'` | Smoothed robust classifier | More tolerant to outliers |
| `'squared_hinge'` | Squared-margin SVM-style loss | Penalizes margin violations more strongly |
| `'perceptron'` | Classic perceptron loss | Very simple linear classifier |
| `'squared_error'` | Regression-oriented loss | Usually better matched with `SGDRegressor` |
| `'huber'` | Robust regression/classification-style loss | Uses `epsilon` |
| `'epsilon_insensitive'` | SVR-style margin loss | Uses `epsilon` |
| `'squared_epsilon_insensitive'` | Squared SVR-style loss | Uses `epsilon` |

Rule of thumb:

* Use `'hinge'` when you want a linear SVM-style classifier.
* Use `'log_loss'` when you want logistic regression behavior and probabilities.
* Use `'modified_huber'` when you want something smoother and more robust.

---

### `penalty` options

| `penalty` | Meaning | Practical effect |
|---|---|---|
| `'l2'` | Ridge-style regularization | Default, stable, common |
| `'l1'` | Lasso-style regularization | Can push weights exactly to zero |
| `'elasticnet'` | Mix of L1 and L2 | Controlled by `l1_ratio` |
| `None` | No regularization | Usually riskier, easier to overfit |

---

### Learning-rate schedules

This is the closest thing `SGDClassifier` has to a "strategy" setting.

| `learning_rate` | Update rule intuition | When to use it |
|---|---|---|
| `'optimal'` | Automatically chosen decaying step size | Good default |
| `'constant'` | Always use `eta0` | Simple, but easy to make unstable |
| `'invscaling'` | Gradually shrink step size over time | Useful when you want controlled decay |
| `'adaptive'` | Keep `eta0`, then shrink only when progress stalls | Practical when tuning manually |
| `'pa1'` | Passive-Aggressive I update rule | Only with `loss='hinge'` |
| `'pa2'` | Passive-Aggressive II update rule | Only with `loss='hinge'` |

#### What each one means

* `'optimal'`: Scikit-learn chooses a heuristic decay schedule for you. This is the default and usually the best place to start.
* `'constant'`: Every update uses the same learning rate `eta0`.
* `'invscaling'`: The learning rate shrinks over time according to `eta = eta0 / t^power_t`.
* `'adaptive'`: Start with `eta0`; if training stops improving for `n_iter_no_change` epochs, divide the learning rate by 5.
* `'pa1'`: Passive-Aggressive I. More margin-driven, only valid with hinge loss.
* `'pa2'`: Passive-Aggressive II. Similar idea, but regularizes the update differently.

---

### Practical tips

* **Scale your features.** `SGDClassifier` usually works much better when features are centered and scaled.
* **Use `loss='log_loss'` for probabilities.** If you need `predict_proba`, hinge loss is not the right choice.
* **Use `class_weight='balanced'` for imbalanced classes.** This can help when one class is rare.
* **Try `average=True` on noisy data.** Weight averaging often stabilizes SGD.
* **Tune `alpha` carefully.** Too large can underfit; too small can overfit.

---

### Example: MNIST "5" vs "not 5"

```python
from sklearn.linear_model import SGDClassifier

sgd_clf = SGDClassifier(
    loss="hinge",           # linear SVM behavior
    penalty="l2",           # standard regularization
    learning_rate="optimal",
    random_state=42,
)

sgd_clf.fit(X_train, y_train_5)
print(sgd_clf.predict([X[0]]))
```

This trains a **linear binary classifier** that tries to separate digit `5` from all other digits.

With your current MNIST example:

* `loss='hinge'` means "train a linear SVM-style classifier"
* `penalty='l2'` keeps the weights from growing too large
* `learning_rate='optimal'` controls how aggressively SGD updates the weights over time


---

### $k$-Fold Cross-Validation

If you just split your data once into a training set (80%) and a testing set (20%), you might accidentally put all the "easy" examples in the test set, making your model look like a genius when it's not. Cross-validation ensures every single data point gets a turn being the "test" subject.

```
Entire Dataset: [==================================================]

Split into 5 equal parts (Folds):
[ Fold 1 ]  [ Fold 2 ]  [ Fold 3 ]  [ Fold 4 ]  [ Fold 5 ]

The Loop (Training & Evaluating 5 separate times):

Iteration 1:  [  TEST  ]  [ TRAIN  ]  [ TRAIN  ]  [ TRAIN  ]  [ TRAIN  ]  --> Score 1
Iteration 2:  [ TRAIN  ]  [  TEST  ]  [ TRAIN  ]  [ TRAIN  ]  [ TRAIN  ]  --> Score 2
Iteration 3:  [ TRAIN  ]  [ TRAIN  ]  [  TEST  ]  [ TRAIN  ]  [ TRAIN  ]  --> Score 3
Iteration 4:  [ TRAIN  ]  [ TRAIN  ]  [ TRAIN  ]  [  TEST  ]  [ TRAIN  ]  --> Score 4
Iteration 5:  [ TRAIN  ]  [ TRAIN  ]  [ TRAIN  ]  [ TRAIN  ]  [  TEST  ]  --> Score 5

Final Model Performance = Average(Score 1, Score 2, Score 3, Score 4, Score 5)
```

If you run a 5-fold cross-validation and Fold 4 gets a 98% accuracy while the others get around 85%, you do not keep the model from Fold 4.

Why? Because Fold 4 isn't a "better model"—it just got a lucky split of data. It happened to be tested on the easiest examples in your dataset. If you deploy the Fold 4 model into the real world, its performance will likely crash back down to 85%. Picking the highest-scoring fold is a form of data leakage; you are optimizing for the test set rather than finding the true generalized capability of the algorithm.

If they take five practice tests over a month, their scores might look like this:

Test 1: 85%

Test 2: 82%

Test 3: 78% (A particularly brutal physics section)

Test 4: 95% (Happened to ask exactly what they studied the night before)

Test 5: 86%

You wouldn't look at Test 4 and declare, "You are officially a 95% student!" That 95% is an illusion caused by a lucky set of questions. To estimate how they will actually do on the final exam day, you average the scores (85.2%).


1. Algorithm A vs. Algorithm B
You want to know if a Random Forest or a Support Vector Machine (SVM) is better for your specific dataset.

You run 5-fold CV on the Random Forest. The average accuracy is 82%.

You run 5-fold CV on the SVM. The average accuracy is 88%.

Conclusion: You choose SVM as your champion algorithm because it proved to be more stable and accurate across all variations of your data.

2. Tuning Hyperparameters
Now you know SVM is the best algorithm, but what should its specific mathematical settings (like the C parameter or the kernel) be?

You run 5-fold CV on an SVM with C=1. Average = 88%.

You run 5-fold CV on an SVM with C=10. Average = 91%.

Conclusion: You choose C=10 as your optimal hyperparameter.

The Final Step (The "Aha!" Moment)
So, if you throw away all those temporary models created during the cross-validation loops, what do you actually deploy to production?

Once cross-validation has helped you identify the winning algorithm (SVM) and the winning settings (C=10), you train one brand new, final model on 100% of your data using those exact settings.

Cross-validation isn't about building the final model; it's the testing ground to figure out how to build the final model.



---
```
SUPERVISED LEARNING
        │
        ├─ Classification
        │      Output → Category
        │      f(x) → {class1, class2}
        │
        │      Examples
        │      • Spam / Not Spam
        │      • Fraud / Legit
        │      • Cat / Dog
        │
        └─ Regression
               Output → Number
               f(x) → ℝ

               Examples
               • House price
               • Stock price
               • Temperature
```

### Decision Trees — Classification Splitting

#### Core Idea
A decision tree chooses the split that **reduces impurity the most**.


---

#### Impurity Metrics

#### Entropy
Measures **disorder** in the data.

H = - Σ pᵢ log₂(pᵢ)

| Situation | Entropy |
|---|---|
| Pure node | 0 |
| Mixed node | High |
| 50/50 classes | Maximum |

---

##### Gini Impurity
Measures probability of **misclassification**.

G = 1 - Σ pᵢ²

| Situation | Gini |
|---|---|
| Pure node | 0 |
| Mixed node | Higher |

---

#### Split Selection

Information Gain:

IG = H(parent) − Σ (n_child / n_parent) * H(child)

Tree chooses the split with **highest information gain**.

---

#### Entropy vs Gini

| Metric | Used By | Notes |
|---|---|---|
| Entropy | ID3, C4.5 | Uses log, slightly slower |
| Gini | CART, sklearn | Faster, commonly used |

In practice, **both give very similar trees**.

---

```mermaid
flowchart TD
    %% Data Definitions
    I[Instances <br> Inputs or objects <br> e.g., People of various heights]
    
    %% Core Concepts
    subgraph Ideas [The Conceptual Space]
        C[Concept <br> Function mapping input to an output <br> e.g., Mapping people to True/False for 'Tall']
        TC[Target Concept <br> The ACTUAL correct function we want to find]
        HC[Hypothesis Class <br> The set of all possible functions we are willing to consider]
        CC[Candidate Concept <br> The function we GUESS might be the target <br> e.g., 'If over 6ft, then Tall']
    end

    %% Datasets
    Tr[Training Set <br> Instances paired with correct labels <br> e.g., 'Person A is Tall', 'Person B is Not']
    Te[Testing Set <br> New, unseen instances paired with labels <br> used to prove generalization]

    %% Relationships
    I --> C
    C --> TC
    HC --> |We select a| CC
    Tr --> |Used to figure out| CC
    Te --> |Used to evaluate| CC
    CC -.-> |Our goal is to match| TC
```

> **Instances:** These are the inputs or vectors of attributes that define your input space. For example, these could be pictures, credit scores, or people you are evaluating for tallness.

> **Concept:** This is a function that maps objects in the world to membership in a set. For instance, it maps inputs to an output space like true or false.

> **Candidate Concept:** This is a specific concept from your hypothesis class that you think might actually be the target concept.

> **Target Concept:** This is the specific actual answer or function we are trying to find.

> **Hypothesis Class**: This represents the set of all concepts or functions that you are willing to entertain.

> **Training Set:** This is a set of inputs paired with their correct labels. It serves as the basis for figuring out the correct concept through inductive learning. 

> **Testing Set:** This looks just like a training set but contains examples you did not see during training. It is used to determine if your candidate concept is accurate and to prove that you can generalize beyond memorization.


```mermaid
flowchart LR
    subgraph Inputs [Input Features]
        direction TB
        F1(Type: Italian, French, Thai...)
        F2(Atmosphere: Fancy, Casual...)
        F3(Occupied: Yes / No)
        F4(Hot Date: Yes / No)
    end

    DT{Decision Tree}

    subgraph Output [Binary Classification]
        O1((Enter Restaurant?<br>Yes / No))
    end

    F1 --> DT
    F2 --> DT
    F3 --> DT
    F4 --> DT
    DT --> O1
    
    classDef inputs fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef model fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    classDef output fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;
    
    class F1,F2,F3,F4 inputs;
    class DT model;
    class O1 output;
```


```mermaid
flowchart TD
    %% Define Node Shapes
    Hungry((Hungry?))
    Rainy((Rainy?))
    Type((Type?))
    
    %% Define Leaf Shapes
    GoIn[Go In: True]
    Unknown1[...]
    Unknown2[...]
    Unknown3[...]
    Unknown4[...]

    %% Connections for 'Hungry = Yes'
    Hungry -- Yes --> Rainy
    Rainy -- No --> GoIn
    Rainy -- Yes --> Unknown1

    %% Connections for 'Hungry = No'
    Hungry -- No --> Type
    Type -- Thai --> Unknown2
    Type -- Italian --> Unknown3
    Type -- French Fries --> Unknown4
    
    %% Styling
    classDef node fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef leaf fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;
    
    class Hungry,Rainy,Type node;
    class GoIn,Unknown1,Unknown2,Unknown3,Unknown4 leaf;
```


---
<br/>
<br/>

| Occupied | Type | Rainy | Hungry | Hot Date | Happiness | Class |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| T | Pizza | T | T | T | T | NOGO |
| F | Thai | T | T | T | F | NOGO |
| T | Thai | F | T | T | F | GO |
| F | Other | F | T | T | F | NOGO |
| T | Other | F | T | T | T | GO |


```mermaid
flowchart TD
    %% Define Decision Nodes
    Occupied((Occupied?))
    Type((Type?))
    Happy((Happy?))
    
    %% Define Leaves (Outputs)
    NoGo1[No Go]
    NoGo2[No Go]
    Go1[Go]
    Go2[Go]
    NoGo3[No Go]

    %% Root logic
    Occupied -- False --> NoGo1
    Occupied -- True --> Type

    %% Type logic
    Type -- Pizza --> NoGo2
    Type -- Thai --> Go1
    Type -- Other --> Happy

    %% Happiness logic
    Happy -- True --> Go2
    Happy -- False --> NoGo3
    
    %% Styling
    classDef node fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef leafNo fill:#ffebee,stroke:#b71c1c,stroke-width:2px;
    classDef leafGo fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;
    
    class Occupied,Type,Happy node;
    class NoGo1,NoGo2,NoGo3 leafNo;
    class Go1,Go2 leafGo;
```


Key Takeaways from the Quiz
Few critical rules about how decision trees function in machine learning:

> Top-Down Traversal: You must always start at the root (the very top) of the tree and ask the questions in order as you move downwards.

> Bottom-Up Fails: You cannot jump to the bottom of the tree and work upwards, as you would bypass the conditional logic of the other nodes and arrive at the wrong answer.

> Irrelevant Features: Even though a dataset might have many features (like "hot date", "hungry", or "raining"), a specific decision tree might only use a subset of them (like "occupied", "type", and "happy").

> Testing Set: The table of hypothetical restaurant visits represents a testing set, which is used to check if the tree generalizes correctly to new examples.

> Candidate Concepts: The specific tree drawn above is considered a "candidate concept". There are many possible trees that could have been built using different combinations of the available features.
---
