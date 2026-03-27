# `augment.py` — Synthesising New Training Data with Simple Transforms

## What this file does

This module creates **new training examples** by applying small, realistic transformations to existing MNIST images. Instead of collecting more handwritten digits (expensive and slow), we programmatically generate variations that teach the network to be robust to minor differences in how people write.

Two transforms are available:
- **Pixel shifting** — slides the digit a few pixels in any direction, simulating variation in where someone writes on the page.
- **Gaussian noise** — adds random fuzz to pixel values, simulating imperfect scanning or slight pen-pressure variations.

The `augment_batch()` function randomly applies these transforms to a fraction of the training set and appends the results, growing the dataset without duplicating the original data.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **Data augmentation** | Artificially expanding the training set by applying label-preserving transformations to existing data. |
| **Regularisation** | Any technique that prevents the model from memorising the training data. Augmentation is an implicit form of regularisation. |
| **Overfitting** | When the model performs well on training data but poorly on unseen data — it has memorised rather than generalised. |
| **Label-preserving transforms** | Augmentations must not change the meaning of the label. Shifting a "3" two pixels right is still a "3", but rotating it 180° makes it ambiguous. |

---

## Why augmentation helps

A neural network only learns from the training examples it sees. If it sees the same 54,000 images over and over, it can (and will) memorise idiosyncratic details — a specific pixel being bright, a particular stroke thickness — that don't generalise to new handwriting.

Augmentation breaks this memorisation by presenting **slightly different versions** each time:

```
Original "7"        Shifted right 2px    With Gaussian noise
┌──────────┐        ┌──────────┐        ┌──────────┐
│    ##     │        │      ##  │        │    #.#   │
│   ##      │        │     ##   │        │   ##     │
│  ##       │  →     │    ##    │  →     │  .##.    │
│ ##        │        │   ##     │        │ #.#      │
│##         │        │  ##      │        │##.  .    │
└──────────┘        └──────────┘        └──────────┘
Label: 7             Label: 7            Label: 7
```

The network now learns "a 7 is a diagonal stroke" rather than "a 7 is these exact pixels in these exact positions." This is the difference between **understanding** and **memorising**.

### How much augmentation?

- **Too little** (1–5%): negligible effect, barely any new variation.
- **Just right** (10–30%): meaningful diversity without overwhelming the original distribution.
- **Too much** (>50%): the augmented samples dominate, and if the augmentation is unrealistic, the network learns artificial patterns.

We default to 20%, which is conservative and safe for MNIST.

---

## Code walkthrough

### `shift_image(image, dx, dy)` — translating pixels on a grid

```python
img_2d = image.reshape(28, 28).copy()
```

We reshape from flat (784,) to spatial (28, 28) because shifting is a 2D operation. The `.copy()` prevents modifying the original array.

```python
img_2d = np.roll(img_2d, dy, axis=0)
if dy > 0:
    img_2d[:dy, :] = 0.0
else:
    img_2d[dy:, :] = 0.0
```

**How `np.roll` works:**

`np.roll(array, shift, axis)` moves elements along the specified axis. Elements that "fall off" one end wrap around to the other:

```
Original row:    [A, B, C, D, E]
np.roll(..., 2): [D, E, A, B, C]   ← D and E wrapped around from the right
```

For image translation, we DON'T want the wrapping — a digit shifted right shouldn't reappear on the left. So after rolling, we zero out the wrapped rows/columns:

```
After np.roll(..., dy=2, axis=0):    After zeroing wrapped rows:
┌──────────┐                         ┌──────────┐
│ row 26   │  ← wrapped from bottom  │ 0 0 0 0  │  ← zeroed
│ row 27   │  ← wrapped from bottom  │ 0 0 0 0  │  ← zeroed
│ row 0    │                         │ row 0    │
│ row 1    │                         │ row 1    │
│  ...     │                         │  ...     │
└──────────┘                         └──────────┘
```

The same logic applies horizontally with `axis=1` for `dx`.

### `add_noise(image, noise_level=0.05)` — Gaussian perturbation

```python
noise = np.random.randn(*image.shape).astype(np.float32) * noise_level
noisy = np.clip(image + noise, 0.0, 1.0)
```

**Line by line:**

1. `np.random.randn(*image.shape)` — generates noise from a standard normal distribution N(0, 1). The `*` unpacks the shape tuple so `randn(784,)` is called.
2. `* noise_level` — scales the noise. With `noise_level=0.05`, ~95% of noise values fall within ±0.10 (two standard deviations).
3. `np.clip(... , 0.0, 1.0)` — ensures pixels stay in the valid [0, 1] range. Without this, a pixel at 0.98 plus noise 0.05 would become 1.03, which is outside the expected input distribution.

### `augment_batch(images, labels, augment_fraction=0.2, seed=42)`

```python
rng = np.random.default_rng(seed)
aug_indices = rng.choice(n, size=num_augment, replace=False)
```

We randomly select `num_augment` images (without replacement) to serve as "source" images for augmentation. Each selected image gets a random combination of transforms:

```python
apply_shift = rng.random() < 0.5    # 50% chance of shifting
apply_noise = rng.random() < 0.5    # 50% chance of noise
```

This gives four possible outcomes for each augmented image:

| Shift? | Noise? | Probability | Result |
|---|---|---|---|
| Yes | Yes | 25% | Both transforms applied |
| Yes | No | 25% | Only shifted |
| No | Yes | 25% | Only noisy |
| No | No | 25% | Unchanged copy (mild oversampling) |

The augmented images are then concatenated with the originals:

```python
combined_images = np.concatenate([images, aug_images], axis=0)
combined_labels = np.concatenate([labels, aug_labels], axis=0)
```

The labels are simply copied from the source images — the transforms are label-preserving.

---

## Common mistakes

### 1. Augmenting test or validation data

```python
# WRONG — augmenting the test set
test_images, test_labels = augment_batch(test_images, test_labels)

# RIGHT — only augment training data
train_images, train_labels = augment_batch(train_images, train_labels)
# val and test stay untouched
```

The whole point of test/validation data is to measure performance on **real, unmodified** examples. Augmenting them defeats the purpose — you'd be testing on synthetic data that doesn't represent the real world.

### 2. Too much noise

```python
# WRONG — noise_level=0.5 is half the pixel range!
noisy = add_noise(image, noise_level=0.5)
# The image becomes a random blur — the digit is barely visible.
# The network learns "noisy blobs" instead of handwritten digits.

# RIGHT — subtle noise that preserves the digit structure
noisy = add_noise(image, noise_level=0.05)
```

A good rule of thumb: if you can't recognise the digit after augmentation, neither can the network, and you're just adding noise to the labels.

### 3. Too large shifts

```python
# WRONG — shifting by 10 pixels on a 28×28 image
shifted = shift_image(image, dx=10, dy=0)
# More than a third of the image is now black zeros.
# Thin strokes may disappear entirely.

# RIGHT — small shifts that keep the digit visible
shifted = shift_image(image, dx=2, dy=-1)
```

MNIST digits are roughly centred and about 20 pixels tall. Shifting by more than 3–4 pixels starts cutting off parts of the digit, which changes the effective label (a "9" that loses its top loop might look like a "1").

### 4. Augmenting before splitting

```python
# WRONG — augment first, then split
augmented_images, augmented_labels = augment_batch(all_images, all_labels)
train, val = split(augmented_images)
# An image and its shifted twin might end up in different sets!
# The model "sees" the validation image during training (via its twin).

# RIGHT — split first, then augment only training data
train, val = split(all_images)
train_aug, train_labels_aug = augment_batch(train, train_labels)
```

### 5. Forgetting to clip after adding noise

```python
# WRONG — pixel values can exceed [0, 1]
noisy = image + np.random.randn(*image.shape) * 0.05
# Some values might be -0.03 or 1.04

# RIGHT — always clip to the valid range
noisy = np.clip(image + np.random.randn(*image.shape) * 0.05, 0.0, 1.0)
```

---

## Try this

1. **Visualise augmented images with matplotlib.** Pick a training image and show the original next to its shifted, noisy, and both-transforms versions side by side:

   ```python
   import matplotlib.pyplot as plt
   from 02_etl.preprocess import prepare_mnist
   from 02_etl.augment import shift_image, add_noise

   data = prepare_mnist()
   img = data["train_images"][0]

   fig, axes = plt.subplots(1, 4, figsize=(12, 3))
   titles = ["Original", "Shifted (2, -1)", "Noisy (0.05)", "Both"]
   versions = [
       img,
       shift_image(img, 2, -1),
       add_noise(img, 0.05),
       add_noise(shift_image(img, 1, 1), 0.05),
   ]
   for ax, title, v in zip(axes, titles, versions):
       ax.imshow(v.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
       ax.set_title(title)
       ax.axis("off")
   plt.tight_layout()
   plt.show()
   ```

2. **Measure the impact on training accuracy.** Train a simple model (once you build one) with and without augmentation and compare the validation accuracy. You should see augmentation help more as the model gets larger (more prone to overfitting).

3. **Implement a rotation augmentation.** Write a `rotate_image(image, angle_degrees)` function that rotates the image by a small angle (±10°). You'll need to implement a rotation matrix and bilinear interpolation in pure numpy — a great exercise! Hint: use the 2×2 rotation matrix `[[cos θ, -sin θ], [sin θ, cos θ]]` to map destination pixels back to source coordinates.

4. **Try different augment_fraction values.** Run the full pipeline with 0.1, 0.2, 0.5, and 1.0. At what point does augmentation start hurting? (Hint: look at both training and validation loss.)
