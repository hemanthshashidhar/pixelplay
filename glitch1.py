from PIL import Image
import numpy as np
import cv2
import random

INPUT_IMAGE = "input/image2.jpg"
OUTPUT_IMAGE = "output/glitch_chunk4.jpg"

img = Image.open(INPUT_IMAGE).convert("L")
img = np.array(img)

h, w = img.shape

output = img.copy()

# ----------------------------
# SUBJECT MASK
# ----------------------------

blur = cv2.GaussianBlur(img, (5, 5), 0)

_, mask = cv2.threshold(
    blur,
    180,
    255,
    cv2.THRESH_BINARY_INV
)

kernel = np.ones((7, 7), np.uint8)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)

# ----------------------------
# CHUNK DISSOLVE 
# ----------------------------

for y in range(0, h, 4):

    if random.random() < 0.45:
        continue

    row_mask = mask[y]

    positions = np.where(row_mask > 0)[0]

    if len(positions) == 0:
        continue

    left = positions.min()
    right = positions.max()

    if right - left < 20:
        continue

    chunk_width = random.randint(
        20,
        min(120, right - left)
    )

    start = random.randint(
        left,
        right - chunk_width
    )

    chunk = output[
        y:y+4,
        start:start+chunk_width
    ].copy()

    shift = random.randint(
        50,
        350
    )

    target = start + shift

    if target >= w:
        continue

    target_end = min(
        w,
        target + chunk_width
    )

    valid_width = target_end - target

    chunk = chunk[:, :valid_width]

    # fade while moving

    fade = np.linspace(
        1.0,
        0.0,
        valid_width
    )

    fade = np.tile(
        fade,
        (chunk.shape[0], 1)
    )

    blended = (
        chunk * fade +
        255 * (1 - fade)
    ).astype(np.uint8)

    output[
        y:y+4,
        target:target_end
    ] = np.minimum(
        output[
            y:y+4,
            target:target_end
        ],
        blended
    )

# ----------------------------
# OPTIONAL SCANLINES
# ----------------------------

for y in range(0, h, 8):

    if random.random() < 0.3:

        shift = random.randint(
            10,
            80
        )

        row = output[y].copy()

        temp = np.full(
            w,
            255,
            dtype=np.uint8
        )

        temp[shift:] = row[:-shift]

        output[y] = temp

# ----------------------------
# SAVE
# ----------------------------

Image.fromarray(output).save(
    OUTPUT_IMAGE
)

print("saved:", OUTPUT_IMAGE)
