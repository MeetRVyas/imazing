[← API reference](../API.md)

# Video

`VideoStream` reads frames from a camera, file or stream as `Imazing` objects, and can write them to MP4.

It has the attributes `cap`, `fps`, `width`, `height` and `writer`.

Examples assume this setup:

```python
from imazing import VideoStream

stream = VideoStream("input.mp4")
```

A complete loop:

```python
stream.start_recording("output.mp4")
try:
    while (frame := stream.read_frame()) is not None:
        frame.blur(ksize=7)          # keep the size and 3 channels
        stream.write_frame(frame)
finally:
    stream.release()
```

### `VideoStream(source=0)`

Open a video source. Check `cap.isOpened()` to see whether it worked.

**Parameters**

- `source` (`int or str`, default `0`): Camera index, file path or stream URL.

**Returns**

`VideoStream`.

**Raises**

Nothing specific to this method.

**Example**

```python
clip = VideoStream("input.mp4")
print(clip.cap.isOpened(), clip.fps)
clip.release()
```

### `read_frame()`

Read the next frame.

**Parameters**

None.

**Returns**

`Imazing`, or `None` when no frame is available.

**Raises**

Nothing specific to this method.

**Example**

```python
frame = stream.read_frame()
stream.release()
```

### `start_recording(filename, fps=None)`

Open an MP4 (`mp4v`) writer at the source's frame size. The destination folder must exist.

**Parameters**

- `filename` (`str`, required): Output path.
- `fps` (`float or None`, default `None`): Frame rate. `None` uses the source's, or 20.

**Returns**

`None`.

**Raises**

Nothing specific to this method.

**Example**

```python
stream.start_recording("copy.mp4", fps=24)
stream.release()
```

### `write_frame(imazing_obj)`

Append a frame. Does nothing before `start_recording()`. The frame must be BGR and match the source size.

**Parameters**

- `imazing_obj` (`Imazing`, required): Frame to write.

**Returns**

`None`.

**Raises**

Nothing specific to this method.

**Example**

```python
stream.start_recording("copy.mp4")
frame = stream.read_frame()
stream.write_frame(frame)
stream.release()
```

### `release()`

Close the source and writer. Always call it, or the file may be incomplete.

**Parameters**

None.

**Returns**

`None`.

**Raises**

Nothing specific to this method.

**Example**

```python
stream.release()
```

## Limitations

- MP4 output only, without audio.
- No `with` support, so use `try` / `finally`.
