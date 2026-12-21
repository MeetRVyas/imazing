[← API reference](../API.md)

# Pipelines

A pipeline sequences and randomizes calls to `Imazing` or `AnnotatedImage` methods. Every step is called as `step(image, rng=None)`.

**Steps modify their input**, so pass `image.clone()` to keep the original.

Examples assume this setup:

```python
import numpy as np
from imazing import Choice, Compose, Imazing, OneOf, RandInt, Transform, Uniform

img = Imazing("photo.jpg")
```

With annotations, use an `AnnotatedImage` and stick to its [geometry methods](annotations.md#annotatedimage) and pixel-only filters:

```python
from imazing import AnnotatedImage, AnnotationSet, BoundingBox

sample = AnnotatedImage("photo.jpg", AnnotationSet(boxes=[BoundingBox(40, 30, 120, 90)]))
augment = Compose([Transform("flip", p=0.5), Transform("rotate", angle=Uniform(-10, 10))], seed=1)
result = augment(sample.clone())
```

## Steps

### `Transform(name, p=1.0, seed=None, **kwargs)`

Call one method, with probability `p`.

**Parameters**

- `name` (`str`, required): Method name, such as `"blur"`.
- `p` (`float`, default `1.0`): Probability of applying it.
- `seed` (`int or None`, default `None`): Seeds this step's generator. Ignored when the step is nested.
- `**kwargs` (`any`): Keyword arguments for the method. Values with a `sample(rng)` method are drawn on every call.

**Returns**

A step. Calling it returns the result of the last method applied, or the input if skipped.

**Raises**

`ValueError` if `p` is outside 0 to 1. `AttributeError` when run with an unknown method name.

**Example**

```python
step = Transform("rotate", p=0.5, angle=Uniform(-15, 15))
out = step(img.clone())
```

### `Compose(transforms, seed=None)`

Apply steps in order.

**Parameters**

- `transforms` (`sequence`, required): Steps: `Transform`, `OneOf`, `Compose`, or any `f(image, rng)`.
- `seed` (`int or None`, default `None`): Seeds this step's generator. Ignored when the step is nested.

**Returns**

A step. Calling it returns the result of the last method applied, or the input if skipped.

**Raises**

Whatever the steps raise.

**Example**

```python
pipeline = Compose([Transform("flip"), Transform("sharpen")], seed=42)
out = pipeline(img.clone())
```

### `OneOf(transforms, weights=None, p=1.0, seed=None)`

Pick exactly one step at random.

**Parameters**

- `transforms` (`sequence`, required): Candidate steps.
- `weights` (`sequence of float or None`, default `None`): Relative odds; normalized. Use non-negative values with a positive sum.
- `p` (`float`, default `1.0`): Probability that any step runs.
- `seed` (`int or None`, default `None`): Seeds this step's generator. Ignored when the step is nested.

**Returns**

A step. Calling it returns the result of the last method applied, or the input if skipped.

**Raises**

`ValueError` for a bad `p`, a weight count that doesn't match, or unusable weights (when called).

**Example**

```python
pick = OneOf([Transform("blur"), Transform("sharpen")], weights=[3, 1])
out = pick(img.clone())
```

### `reset_seed(seed=None)`

Restart the random generator. `Transform` and `OneOf` have the same method.

**Parameters**

- `seed` (`int or None`, default `None`): New seed. `None` uses fresh randomness.

**Returns**

`None`.

**Raises**

Nothing specific to this method.

**Example**

```python
pipeline = Compose([Transform("flip", p=0.5)])
pipeline.reset_seed(7)
```

## Samplers

A sampler supplies a new value each time a step runs. Any object with a `sample(rng)` method works.

### `Uniform(low, high)`

A float in `[low, high)`.

**Parameters**

- `low` (`float`, required): Lower bound.
- `high` (`float`, required): Upper bound, excluded.

**Returns**

A sampler object.

**Raises**

Nothing specific to this method.

**Example**

```python
Transform("rotate", angle=Uniform(-10, 10))
```

### `RandInt(low, high)`

An integer in `[low, high]`.

**Parameters**

- `low` (`int`, required): Lower bound.
- `high` (`int`, required): Upper bound, included.

**Returns**

A sampler object.

**Raises**

`ValueError` when sampled, if `high < low`.

**Example**

```python
Transform("blur", ksize=RandInt(3, 7))
```

### `Choice(options)`

One item from a list.

**Parameters**

- `options` (`sequence`, required): Values to choose from.

**Returns**

A sampler object.

**Raises**

`ValueError` if empty.

**Example**

```python
Transform("convert_color", mode=Choice(["gray", "bgr"]))
```

### `sample(rng)`

Draw a value directly. `RandInt` and `Choice` have the same method.

**Parameters**

- `rng` (`numpy.random.Generator`, required): Source of randomness.

**Returns**

The sampled value.

**Raises**

Nothing specific to this method.

**Example**

```python
value = Uniform(0, 1).sample(np.random.default_rng(0))
```

## Regional filters

Filters that accept the [region keywords](../API.md#regional-operations) take them as ordinary `Transform` arguments, and samplers work on them too:

```python
mosaic = Compose([
    Transform("pixelate", blocks=RandInt(6, 12), region=(40, 30, 120, 90),
              shape="ellipse", feather=Uniform(0.1, 0.3), expand=0.2),
], seed=3)
out = mosaic(img.clone())
```

A `region` is fixed when you build the step, and it refers to the image's pixels at the moment the step runs. Earlier geometry steps in the same pipeline don't move it. When the regions depend on each image, such as detected faces, use a small function as a step; anything with the signature `f(image, rng)` works:

```python
def anonymize(image, rng=None):
    return image.pixelate(8, region=image.detect_faces(), expand=0.2)

out = Compose([Transform("rotate", angle=Uniform(-10, 10)), anonymize], seed=3)(img.clone())
```

## Limitations

- The seed controls which steps run and which arguments are sampled. Randomness inside `add_noise()` and `augment_random()` comes from the global NumPy and `random` state.
- Inside a pipeline, `augment_random()` is meant for plain images only.
- A fixed `region` is not moved by geometry steps, including on an `AnnotatedImage`.
