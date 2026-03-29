# Optimiser — SGD with Momentum

## What does an optimiser do?

An optimiser takes the gradients computed by backpropagation and uses them to update the network's weights. It answers the question: **"Given that I know which direction is downhill, how far and how fast should I step?"**

---

## Plain SGD: Rolling a ball down a hill

Imagine you're blindfolded on a hilly landscape, and you can only feel the slope under your feet. **Gradient descent** says: "Step downhill, proportional to how steep it is."

```
θ_new = θ_old  −  η · ∇L
```

- **θ** = your position (the network's weights)
- **η** (eta) = learning rate — how big each step is
- **∇L** = the gradient — which direction is uphill (we go the opposite way)

This works, but it has problems:
- **Noisy gradients** from mini-batches make the path zig-zag.
- **Flat regions** (plateaus) give tiny gradients → nearly zero progress.
- **Ravines** (steep in one direction, shallow in another) cause oscillation.

---

## Momentum: The ball accumulates speed

Now imagine the ball has **mass**. It doesn't instantly change direction — it carries momentum from its previous motion.

**Update equations:**

$$v_t = \beta \cdot v_{t-1} - \eta \cdot \nabla L$$

$$\theta_t = \theta_{t-1} + v_t$$

Where:
- **v** = velocity (accumulated gradient history)
- **β** (beta) = momentum coefficient, typically **0.9**
- The velocity blends 90% of the old direction with 10% of the new gradient

### Why does this help?

1. **Smooths noise**: Random mini-batch fluctuations cancel out over time, leaving the consistent downhill direction.
2. **Accelerates through plateaus**: Even with tiny gradients, the ball keeps rolling because of its accumulated speed.
3. **Reduces oscillation**: In ravines, the perpendicular oscillations cancel in the velocity, while the along-the-valley component builds up.

### Intuitive example

Without momentum (plain SGD):
```
Step 1: go left 3 units
Step 2: go right 2 units   ← wasted effort!
Step 3: go left 3 units
Net progress after 3 steps: 4 units left
```

With momentum (β = 0.9):
```
Step 1: velocity = -3.0  → move left 3
Step 2: velocity = 0.9 * (-3) + 2 = -0.7  → still move left
Step 3: velocity = 0.9 * (-0.7) - 3 = -3.63  → accelerating left!
Net progress after 3 steps: 7+ units left
```

The momentum "sees through" the noise and commits to the dominant direction.

---

## Learning Rate Schedules

The learning rate η controls step size. **It's the single most important hyperparameter.**

### The problem with a fixed learning rate

- **Too large**: The network overshoots and bounces around the minimum forever (or diverges entirely).
- **Too small**: Training is painfully slow and may get stuck in bad local minima.
- **Goldilocks**: Works early but is too large once you're near the optimum.

### Step decay: Start big, end small

The solution: **start with a large learning rate, then shrink it over time.**

```
lr(epoch) = initial_lr × drop_factor ^ (epoch // drop_every)
```

With `initial_lr=0.1`, `drop_factor=0.5`, `drop_every=5`:

| Epochs | Learning Rate |
|--------|---------------|
| 0–4    | 0.1           |
| 5–9    | 0.05          |
| 10–14  | 0.025         |
| 15–19  | 0.0125        |

**Analogy**: Driving to a parking spot. You drive fast on the highway (large lr), slow down on the street (medium lr), and crawl into the parking space (small lr).

### Why does this work?

- **Early epochs**: The network is far from optimal. Large steps let it explore the landscape quickly and find the general neighbourhood of a good solution.
- **Later epochs**: The network is close to a good minimum. Large steps would overshoot, so smaller steps let it settle into the precise bottom of the valley.

---

## Common mistakes

1. **Wrong sign in the update**: Writing `θ += η·∇L` instead of `θ -= η·∇L` (or equivalently, `v = β·v + η·∇L; θ += v`). This moves **uphill** and the loss explodes. Our formulation uses `v = β·v − η·∇L; θ += v` so the signs are consistent.

2. **Forgetting to initialise velocities**: If velocities start as `None` or garbage instead of zeros, the first step produces nonsense. Always initialise to zeros.

3. **Not decaying the learning rate**: A fixed lr of 0.1 might get you to 95% accuracy but oscillate forever. Decaying it lets you reach 97%+.

4. **Decaying too aggressively**: Halving every epoch leaves you with lr ≈ 0.0001 by epoch 10. The network stops learning. Halving every 5–10 epochs is usually the sweet spot.

5. **Applying momentum wrong**: Some implementations use `v = β·v + ∇L; θ -= η·v` (Nesterov-style). This is different from classical momentum. Both work, but mixing the two formulations produces bugs.

---

## Try this

1. **Remove momentum** (set β = 0) and train on MNIST. How does accuracy change? How about training speed?

2. **Try different momentum values**: 0.5, 0.9, 0.99. Does higher momentum always help?

3. **Try without LR decay** (fixed lr = 0.1 for all 20 epochs). How does the validation loss behave in later epochs?

4. **Aggressive decay**: Set `drop_every=2`. What happens to the training curve?

5. **Visualise the velocities**: Print the norm of each layer's velocity vector after each epoch. Do they grow? Shrink? What happens at LR drop boundaries?
