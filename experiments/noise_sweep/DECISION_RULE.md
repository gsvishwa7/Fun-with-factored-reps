# Decision rule for the noise-sweep hypothesis (written before the full results were seen)

**Hypothesis (user's).** For some epsilon > 0.5 (Eq. 33 data) the model never learns a product belief, stored either as a direct
sum or as a tensor product, and instead learns the exact joint belief (tensor) directly.
**Strict version (the paper's wording: "factored rep" = direct sum only).** The model is never in the direct-sum state.

Correction: this is NOT a pre-registration of the output-level part. Before writing it I had already seen a and b for every epsilon
(0.5-0.9) at many steps (position_fit.json, position_eq33.png), including the mid-training dip. The a > 0.2 threshold therefore sits
just below the one value I had seen at epsilon 0.8 (0.213). Only the activation shares, their controls and the early-step control
comparison were unseen. Two faults found after writing it:
* The threshold a > 0.2 is a fault in the test, not a safe choice. It discards the faint early signal (a ~ 0.001-0.005, before the
  jump), which is exactly where "goes directly to joint" would make its prediction. Early checkpoints must be judged against the
  noise-trained control instead.
* "Product" is defined as |b/a| < 0.25, but in the bulk of learning b/a is -0.2 to -0.46 (epsilon 0.5-0.6). Such a checkpoint is
  labelled "undecided" even though it is the opposite of joint (b/a = 1). "Goes directly to joint" is refuted by it; "product" is not
  thereby established.

## Per checkpoint, per layer, decide in this order
1. **Has the model learned anything?** Output strength `a` (coefficient of the factored prediction). "Learned" means
   a > 0.2 and a / a_se > 5. If no checkpoint at an epsilon passes, the verdict for that epsilon is **untestable (learned nothing)**,
   not "goes directly to joint".
2. **Belief content (output).** b/a with its standard error: product if |b/a| + 2 se < 0.25; joint if b/a - 2 se > 0.5; otherwise
   **undecided**. (a = 1, b = 0 factored prediction; a = b = 1 joint.)
3. **Belief content (activations).** Unique-J share with the current token partialled out (cond_uJ) in the layers before the last:
   compared against the same quantity for the noise-trained control at the same step and noise level, which is the floor for
   "generic token features".
4. **Storage.** M / T shares and N95 against the ideals for that epsilon; T counts only relative to the control and to what the
   optimal output alone would show (`outputs_factored`, `outputs_joint`).

## What would support each outcome
* **User's hypothesis (goes directly to joint):** at some epsilon > 0.5 the model passes (1), and at every checkpoint where it has
  learned something, content is joint by (2), with cond_uJ clearly above the control. A product-content phase refutes it.
* **Refuted (strict and user's):** there is a checkpoint where the model has learned something and content is product by (2).
* **Untestable:** it never passes (1).
* A product-content phase that cannot be assigned to direct sum or tensor refutes the user's version and leaves the strict one open.

## Known limits, fixed in advance
* b/a can be undecided because the difference between factored and joint predictions is tiny (KL 1e-4 at 0.5, 4e-7 at 0.9).
* One seed, 10,000 steps, batch 10,000: "never" means "not within this training budget".
* In Eq. 33 data at epsilon >= 0.8, tensor and direct-sum storage of a product belief look almost the same, so storage is not decidable there.
