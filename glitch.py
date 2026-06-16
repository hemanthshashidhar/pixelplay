from PIL import Image
import numpy as np
import cv2
import random
 
# ----------------------------------
# CONFIG 
# ----------------------------------

INPUT_IMAGE = "input/image.jpg"
OUTPUT_IMAGE = "output/glitch_portrait.jpg"

MAX_STRETCH = 250
SCANLINE_CHANCE = 0.15

# ----------------------------------
# LOAD IMAGE
# ----------------------------------

img = Image.open(INPUT_IMAGE).convert("L")
pixels = np.array(img)

height, width = pixels.shape

# ----------------------------------
# CREATE SUBJECT MASK
# ----------------------------------

blur = cv2.GaussianBlur(pixels, (5, 5), 0)

_, mask = cv2.threshold(
    blur,
    180,
    255,
    cv2.THRESH_BINARY_INV
)

kernel = np.ones((5, 5), np.uint8)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)

# ----------------------------------
# EDGES 
# ----------------------------------

edges = cv2.Canny(
    pixels,
    120,
    250
)

# ----------------------------------
# OUTPUT STARTS AS ORIGINAL
# ----------------------------------

output = pixels.copy()

# ----------------------------------
# PIXEL DISSOLVE
# ----------------------------------

for y in range(height):

    for x in range(width):

        if mask[y, x] == 0:
            continue

        if edges[y, x] > 0 and random.random() < 0.15:

            stretch = random.randint(
                50,
                MAX_STRETCH
            )

            value = pixels[y, x]

            end_x = min(
                width,
                x + stretch
            )

            fade_length = end_x - x

            for i in range(fade_length):

                alpha = 1 - (i / fade_length)

                new_value = int(
                    value * alpha +
                    255 * (1 - alpha)
                )

                output[y, x + i] = min(
                    output[y, x + i],
                    new_value
                )

# ----------------------------------
# SCANLINES
# ----------------------------------

for y in range(height):

    if random.random() < SCANLINE_CHANCE:

        shift = random.randint(
            10,
            80
        )

        row = output[y].copy()

        temp = np.full(
            width,
            255,
            dtype=np.uint8
        )

        if shift < width:

            temp[shift:] = row[:-shift]

        output[y] = temp

# ----------------------------------
# SAVE
# ----------------------------------

Image.fromarray(output).save(
    OUTPUT_IMAGE
)

print("Saved:", OUTPUT_IMAGE)
