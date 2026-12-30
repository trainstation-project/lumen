# functional/cross_entropy

Cross entropy over the last dimension of logits, `lumen.functional.cross_entropy`. It matches `torch.nn.functional.cross_entropy(input, target, reduction="none")`: one loss per row, `logsumexp(input) - input[target]`. `ignore_index` drops a row whose class is it: no loss and no gradient, and the class itself is never read, so it may be out of range (PyTorch's -100).

## Files

- `__init__.py` exports `cross_entropy`.
- `logits.py` holds `cross_entropy` and `_CrossEntropy`, an `autograd.Function`. The forward traces the row max, the log-sum-exp and a gather of each row's target logit from the flattened logits, and saves the log-sum-exp. The backward is `(exp(x - lse) - one_hot(target)) * g`: one pass over the logits, no extra reduction. An ignored row is sent to class 0 so the gather stays in range, and `kept`, a mask saved by name, zeroes both its loss and its gradient.
- `utils.py` holds `_one_hot`, a target's classes as rows of zeros with a one.

## How it connects

- The MPS compiler runs the traced forward as one row kernel (an online max and sum of exponentials) that also writes each row's log-sum-exp for the gradient.
- `lumen/autograd/fused/cross_entropy.rs` finds a `_CrossEntropy` node whose logits are a dot's output that nothing else reads, and replaces the pair with a linear cross entropy whose backward works a chunk of rows at a time, the rows split into `config.compiler.fused_linear_cross_entropy_num_chunks` chunks. With ignored rows it reads `kept` too and scales the cotangent by it once, before the chunks: an ignored row's gradient is a product with that zero, so no chunk masks anything itself. It chunks only where the cotangent of the losses does not read them: the losses reach it through additions, reductions, reshapes and products with values of their own alone. Where they do not (`mean(loss)**2`), no chunk's cotangent is known until every chunk's loss is, so chunking would recompute logits the forward has already computed; it keeps the losses whole instead, one chunk of every row. It finds `_CrossEntropy` here; its backward (in Rust) builds the one-hot as `_one_hot` does.

## Conventions

- `input` must be float; the result has `input`'s dtype and its shape without the last dimension.
- `target` must have exactly `input.shape[:-1]`, an int32 or int64 class per row in `[0, n)`. Out-of-range classes are not checked.
- There is no reduction argument; callers take the mean or sum themselves.
