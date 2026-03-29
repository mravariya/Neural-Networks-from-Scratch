"""
optimiser.py — SGD with momentum and learning-rate scheduling.

The optimiser takes the gradients computed by backpropagation and uses them
to update the network's weights. Plain SGD just subtracts lr * gradient,
but momentum adds a "velocity" term that smooths out noisy gradients and
helps the optimiser roll through flat regions and shallow local minima.

Update equations (classical momentum):
    v_t  = β · v_{t-1}  −  η · ∇L
    θ_t  = θ_{t-1}  +  v_t

Where:
    θ  = parameters (weights or biases)
    η  = learning rate
    β  = momentum coefficient (typically 0.9)
    ∇L = gradient of the loss w.r.t. θ
    v  = velocity (accumulated gradient direction)

Usage:
    python -m 04_training.optimiser
"""

import numpy as np


# =========================================================================
# SGD with Momentum
# =========================================================================

class SGDMomentum:
    """
    Stochastic Gradient Descent with classical momentum.

    Momentum keeps a running average of past gradients (the "velocity").
    This has two benefits:
      1. Smooths out noisy mini-batch gradients → more stable updates
      2. Accelerates through regions where the gradient consistently
         points in the same direction (like a ball rolling downhill)

    Example
    -------
    >>> opt = SGDMomentum(learning_rate=0.1, momentum=0.9)
    >>> params = network.get_params()      # list of (W, b) tuples
    >>> grads  = network.get_gradients()   # list of (dW, db) tuples
    >>> opt.step(params, grads)            # updates W, b in-place
    """

    def __init__(self, learning_rate=0.1, momentum=0.9):
        """
        Initialise the optimiser.

        Parameters
        ----------
        learning_rate : float
            Step size η — controls how large each update is.
            Too large → training diverges. Too small → training is slow.
        momentum : float
            Momentum coefficient β ∈ [0, 1). Typical values: 0.9 or 0.99.
            β = 0 reduces to plain SGD (no momentum).
            β = 0.9 means ~90 % of the previous velocity carries forward.
        """
        self.learning_rate = learning_rate
        self.momentum = momentum

        # Velocity buffers — one (v_W, v_b) pair per layer.
        # Initialised lazily on the first call to step() so we don't
        # need to know the parameter shapes at construction time.
        self.velocities = None

    def step(self, params, gradients):
        """
        Perform one optimisation step: update all parameters in-place.

        Parameters
        ----------
        params : list of (ndarray, ndarray)
            Current parameter values [(W0, b0), (W1, b1), ...].
            These are the SAME numpy arrays that live inside the network's
            layers, so modifying them here updates the network directly.
        gradients : list of (ndarray, ndarray)
            Parameter gradients [(dW0, db0), (dW1, db1), ...] from the
            most recent backward pass.
        """
        # --- Lazy initialisation of velocity buffers ---
        # On the first call, create zero-valued velocity arrays that
        # match the shape and dtype of each parameter.
        if self.velocities is None:
            self.velocities = []
            for W, b in params:
                # Start with zero velocity (no prior history)
                v_W = np.zeros_like(W)
                v_b = np.zeros_like(b)
                self.velocities.append((v_W, v_b))

        # --- Update each layer's parameters ---
        for i, ((W, b), (dW, db)) in enumerate(zip(params, gradients)):
            v_W, v_b = self.velocities[i]

            # Momentum update for weights:
            #   v_W = β * v_W  -  η * dW
            # The momentum term (β * v_W) carries forward most of the
            # previous velocity. The gradient term (-η * dW) nudges the
            # velocity in the direction of steepest descent.
            v_W = self.momentum * v_W - self.learning_rate * dW

            # Momentum update for biases (same formula, different arrays)
            v_b = self.momentum * v_b - self.learning_rate * db

            # Apply the velocity to the parameters:
            #   θ = θ + v
            # This is an IN-PLACE update. Because W and b are references
            # to the actual numpy arrays inside the network's layers,
            # += modifies the layer weights directly — no copying needed.
            W += v_W
            b += v_b

            # Store the updated velocities for the next step
            self.velocities[i] = (v_W, v_b)

    def set_learning_rate(self, lr):
        """
        Set a new learning rate (called by external schedulers).

        Parameters
        ----------
        lr : float
            New learning rate value.
        """
        self.learning_rate = lr


# =========================================================================
# Learning Rate Scheduler — Step Decay
# =========================================================================

class StepDecayScheduler:
    """
    Reduce the learning rate by a fixed factor every N epochs.

    Formula:
        lr(epoch) = initial_lr × drop_factor ^ (epoch // drop_every)

    Example with initial_lr=0.1, drop_factor=0.5, drop_every=5:
        Epochs  0–4:  lr = 0.1
        Epochs  5–9:  lr = 0.05
        Epochs 10–14: lr = 0.025
        Epochs 15–19: lr = 0.0125

    Why decay the learning rate?
    - Early in training, large steps help explore the loss landscape quickly.
    - Later, the network is close to a good solution and large steps cause
      it to "bounce around" the minimum. Smaller steps let it settle in.
    - This is like approaching a parking spot: drive fast on the highway,
      but slow down to park precisely.
    """

    def __init__(self, initial_lr=0.1, drop_factor=0.5, drop_every=5):
        """
        Parameters
        ----------
        initial_lr : float
            Starting learning rate.
        drop_factor : float
            Multiply lr by this factor at each drop point.
            0.5 = halve the learning rate.
        drop_every : int
            Number of epochs between each drop.
        """
        self.initial_lr = initial_lr
        self.drop_factor = drop_factor
        self.drop_every = drop_every

    def get_lr(self, epoch):
        """
        Compute the learning rate for a given epoch.

        Parameters
        ----------
        epoch : int
            Current epoch number (0-indexed).

        Returns
        -------
        float
            Learning rate for this epoch.
        """
        # Integer division tells us how many times we've dropped so far.
        # epoch=0 → 0 drops, epoch=5 → 1 drop, epoch=10 → 2 drops, ...
        num_drops = epoch // self.drop_every

        # Each drop multiplies by drop_factor, so after k drops:
        #   lr = initial_lr × drop_factor^k
        lr = self.initial_lr * (self.drop_factor ** num_drops)

        return lr


# =========================================================================
# Entrypoint — demonstrate the optimiser and scheduler
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  SGD with Momentum — Demo")
    print("=" * 60)

    # --- Demo 1: StepDecayScheduler ---
    print("\n── Learning Rate Schedule ──")
    scheduler = StepDecayScheduler(initial_lr=0.1, drop_factor=0.5, drop_every=5)
    print(f"  initial_lr={scheduler.initial_lr}, "
          f"drop_factor={scheduler.drop_factor}, "
          f"drop_every={scheduler.drop_every}")
    print()
    for epoch in range(20):
        lr = scheduler.get_lr(epoch)
        # Visual bar to show relative magnitude
        bar_len = int(lr / 0.1 * 40)
        bar = "█" * bar_len
        print(f"  Epoch {epoch:2d}:  lr = {lr:.6f}  {bar}")

    # --- Demo 2: SGDMomentum on a tiny problem ---
    print("\n── SGD Momentum — Toy Optimisation ──")
    print("  Minimising f(x) = x² (optimal x = 0)")
    print()

    # Treat x as a (1, 1) "weight matrix" and dummy (1, 1) "bias"
    x = np.array([[5.0]], dtype=np.float32)  # start far from optimal
    b_dummy = np.array([[0.0]], dtype=np.float32)

    opt = SGDMomentum(learning_rate=0.1, momentum=0.9)

    for step in range(20):
        # Gradient of x² is 2x
        dx = 2.0 * x
        db_dummy = np.zeros_like(b_dummy)

        # Optimiser updates x in-place
        opt.step([(x, b_dummy)], [(dx, db_dummy)])

        loss = float(x[0, 0] ** 2)
        print(f"  Step {step:2d}:  x = {x[0, 0]:+8.4f}  "
              f"loss = {loss:.6f}  "
              f"grad = {dx[0, 0]:+8.4f}")

    print(f"\n  Final x = {x[0, 0]:.6f}  (should be ≈ 0)")
    print("\n✓ Optimiser demo complete!")
