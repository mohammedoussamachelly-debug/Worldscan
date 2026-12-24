# The `.wsplat` format

A small copy of a scene for the web, written by `worldscan compress`. All numbers are
little-endian. The reference decoder is `decode` in `pipeline/src/worldscan/compress.py`;
the one of the viewer is `viewer/src/wsplat.ts`, and a GPU test compares the two.

| Part | Content |
|---|---|
| 8 bytes | `WSPLAT01` |
| 4 bytes | Length of the header |
| Header | JSON: `count`, `block` (256), `coefficients` (colour coefficients per channel), `codebook` and `layers` |
| Codebook | gzip. Absent when `coefficients` is 1 |
| Layers | gzip, one after the other. The header gives the count and the bytes of each |

**Layers.** The first holds the most important 15% of the Gaussians, and each next one is
about twice as large. A viewer can draw after each layer. Inside a layer, Gaussians follow
a Z-order curve, so that a block of 256 covers a small region.

**Columns.** Numbers are stored by column, and inside a column all first bytes come before
all second bytes. A layer has these columns, in this order:

| Column | Type | Meaning |
|---|---|---|
| Limits, 18 per block | float32 | Lowest x, y, z then highest x, y, z: of the positions, the scales and the base colours |
| Position, 3 | uint16 | Between the limits of the block: `low + value / 65535 * (high - low)` |
| Logarithm of the scale, 3 | uint8 | The same, with 255 |
| Base colour, 3 | uint8 | The same, with 255. Spherical harmonic of degree 0 |
| Opacity | uint8 | `value / 255` |
| Rotation | uint32 | Bits 30-31: which of w, x, y, z is the largest. Then the three others, 10 bits each, from -1/√2 to 1/√2. The largest is positive and follows from them |
| Codebook entry | uint16 | Absent without a codebook |

**Codebook.** Each entry holds the coefficients of degree 1 and above, as `r, g, b` of
coefficient 1, then of coefficient 2, and so on. They are int8 columns:
`value / 127 * limit`, with `limit` from the header.
