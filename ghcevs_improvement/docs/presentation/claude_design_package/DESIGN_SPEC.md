# Design spec (match `reference/LAYOUT_EXAMPLE.pdf`)

## Canvas
- 16:9, 13.33 × 7.5 in (960 × 540 pt), exported as PDF.
- Background: very light grey-white, `#F7F9FC`.
- Footer: a thin light-grey line near the bottom with the slide number at the bottom right, small and grey.

## Title bar (every slide)
- Full-width navy bar at the top, about 0.7 in high, colour `#133D6B`.
- Slide title in white, bold, left-aligned, about 26–28 pt.

## Typography
- Clean sans-serif (Aptos, Segoe UI or Inter); one family throughout.
- Box headings: navy `#133D6B`, bold, 18–20 pt.
- Body and bullets: dark grey `#1F2933`, 12–14 pt. Keep bullets short (one line where possible).
- Key questions and challenges: bold. Use red `#D64545` only for the single "core challenge" or "gap" element.

## Boxes
- Rounded rectangles (radius about 8 px) with a 1.5 px coloured border and a pale fill of the same hue:

| Role | Border | Fill |
|---|---|---|
| blue (default / background) | `#2F6DB5` | `#EAF2FB` |
| orange (control / hypotheses) | `#E9A23B` | `#FFF4E0` |
| green (verification / metrics) | `#4CAF6E` | `#EAF6EE` |
| red (gap / challenge) | `#D64545` | `#FDECEC` |
| purple (re-check / extra) | `#7B5CC4` | `#F1EEFA` |

- Inside a theme box, a question can sit in a white pill with a coloured border at the bottom of the box (as on example slide 3).

## Flows
- Horizontal chains of small rounded boxes joined by solid blue chevron arrows (`#2F6DB5`), as in the example's "Core Challenge" strip and slide 3's bottom flow.
- Vertical "contribution flow" stack: thin pill-shaped boxes with coloured outlines, one per step (example slide 4, bottom right).

## Density
- Slides are dense but tidy: 2–5 boxes per slide in a clear grid, aligned edges, consistent gaps (about 0.2 in).
- No stock photos and no decorative icons. Diagrams and text only.
- Charts and figures from `assets/` keep their own colours; place them on white cards with a thin grey border.
