# Metrics — Measuring How Good Your Model Is

## Why isn't accuracy enough?

Accuracy tells you **what fraction of predictions were correct**. It's simple and intuitive, but it can be misleading.

**Example**: Suppose 90% of your dataset is class A and 10% is class B. A model that ALWAYS predicts class A gets 90% accuracy — without learning anything at all! We need deeper metrics to catch this.

For MNIST, the classes are roughly balanced (~10% each), so accuracy works well. But it's good practice to always check precision, recall, and F1.

---

## Accuracy

$$\text{Accuracy} = \frac{\text{Number of correct predictions}}{\text{Total predictions}}$$

**Analogy**: If you take a 100-question exam and get 85 right, your accuracy is 85%.

**In code**: Compare `argmax(predictions)` with `argmax(targets)` for each sample, then take the mean.

---

## Precision

$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$

**"Of everything I predicted as class c, how many actually were class c?"**

**Analogy**: You're a spam filter. Precision = "Of the emails I flagged as spam, how many were actually spam?" High precision means few false alarms.

- **High precision**: Rarely misclassifies other digits as c. When it says "this is a 7", it's almost always right.
- **Low precision**: Frequently calls non-c digits as c. Many false positives.

---

## Recall

$$\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$

**"Of everything that IS class c, how many did I find?"**

**Analogy**: You're searching for all the cats in a photo album. Recall = "Of all actual cat photos, how many did I find?" High recall means few missed cats.

- **High recall**: Catches almost every instance of digit c. Very few misses.
- **Low recall**: Misses many instances of c (classifies them as other digits). Many false negatives.

---

## F1-Score

$$F1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

The **harmonic mean** of precision and recall. It's high only when BOTH precision AND recall are high.

**Why harmonic mean instead of arithmetic mean?** The harmonic mean penalises extreme imbalances. If precision = 1.0 and recall = 0.01:
- Arithmetic mean: (1.0 + 0.01) / 2 = 0.505 (looks okay!)
- Harmonic mean: 2 × 1.0 × 0.01 / 1.01 = 0.02 (correctly shows the model is bad)

---

## Confusion Matrix

A confusion matrix is a table where:
- **Rows** = what the model predicted
- **Columns** = what the true label was
- **Cell [i, j]** = number of times the model predicted class i when the truth was class j

For MNIST (10 classes), it's a 10×10 grid:

```
Predicted ↓ / True →   0     1     2     3     4     5     6     7     8     9
         0          [ 975    0     1     0     0     1     2     1     0     0 ]
         1          [   0  1130    2     1     0     0     1     3     0     1 ]
         2          [   1    1  1020    2     1     0     1     4     2     0 ]
         ...
```

### How to read it

- **Diagonal** = correct predictions. Higher is better.
- **Off-diagonal** = mistakes. Shows WHICH classes get confused with each other.
- **Row sum** = total times we predicted that class.
- **Column sum** = total true instances of that class.

### What to look for

- A "bright" diagonal with near-zero off-diagonal entries = great model.
- Common MNIST confusions: 4↔9, 3↔5, 7↔1 (these digits look similar!).
- A row with many entries across columns = the model is "trigger-happy" for that class (low precision).
- A column spread across many rows = the model struggles to recognise that class (low recall).

---

## Common mistakes

1. **Using argmax on integer labels**: If your targets are already integer labels (not one-hot), `argmax` will give wrong results. Make sure both predictions and targets are in the same format.

2. **Confusion matrix axis convention**: Some implementations use rows=true, cols=predicted. Others (like ours) use rows=predicted, cols=true. Always check which convention you're using before interpreting results.

3. **Forgetting zero-division protection**: If no samples are predicted as class c, precision has a 0/0 division. Always add a check.

4. **Evaluating on training data**: Metrics on training data tell you about memorisation, not generalisation. Always report test-set metrics as the final result.

---

## Try this

1. **Inspect the confusion matrix** after training on MNIST. Which digit pairs get confused most often? Does this match your intuition about which digits look similar?

2. **Find the hardest digit**: Which class has the lowest F1-score? Look at some misclassified examples — can you see why the model struggles?

3. **Artificially imbalance the dataset**: Remove 90% of digit 5 from training. How does accuracy change? How about the F1-score for digit 5?

4. **Compute metrics at different training stages**: Save predictions after epoch 1, 5, 10, and 20. How does the confusion matrix evolve? Do the same digit pairs stay confusing, or does the pattern change?
