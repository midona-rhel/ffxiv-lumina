# Sky reflections

Work in progress.

## Intent

- Glossy surfaces should reflect the live sky's colour and brightness.
- Today the game shows a flat ambient colour in those reflections, and its 8-bit reflection cube cannot hold anything brighter than white.
- Lumina swaps in an HDR copy of the game's reflection cube and fills only its sky directions with the live sky.
- Buildings and walls stay as the game baked them.
- Interiors, caves and housing are left unchanged.
