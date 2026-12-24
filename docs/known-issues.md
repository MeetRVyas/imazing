[← API reference](API.md)

# Known issues

| Limitation | Workaround |
|---|---|
| Frontal-face detection misses profile, tilted and small faces, so `apps.anonymize` can too. | Check the output; pass your own detector as `targets=`. |
| `apps.find_document` can miss, or misplace a corner, when the paper is heavily shadowed or the surface is strongly patterned. | Check the result, or pass `corners=` to `scan_document`. |
| `apps` video functions drop the audio track. | Copy it back with `ffmpeg`. |
| `flip(vertical=True)` flips both axes because `horizontal` defaults to `True`. | Pass `horizontal=False`. |
| Flat images hash alike, so `deduplicate()` treats solid black and solid white as duplicates. | Compare mean brightness as well. |
| Multi-part COCO polygons become one annotation per part after a round trip. | Keep the original JSON for multi-part objects. |
| YOLO and VOC export boxes only. | Use COCO for polygons. |
| Loading a URL fetches whatever it points to. | Validate untrusted URLs first. |
