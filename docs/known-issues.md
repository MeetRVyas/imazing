[← API reference](API.md)

# Known issues

| Limitation | Workaround |
|---|---|
| EXIF orientation is ignored, so phone photos can load rotated. | Apply `PIL.ImageOps.exif_transpose` before loading. |
| `flip(vertical=True)` flips both axes because `horizontal` defaults to `True`. | Pass `horizontal=False`. |
| Flat images hash alike, so `deduplicate()` treats solid black and solid white as duplicates. | Compare mean brightness as well. |
| Multi-part COCO polygons become one annotation per part after a round trip. | Keep the original JSON for multi-part objects. |
| YOLO and VOC export boxes only. | Use COCO for polygons. |
| Loading a URL fetches whatever it points to. | Validate untrusted URLs first. |
