# Global illumination

Work in progress.

Global illumination replaces the game's GTAO implementation. Ground-truth ambient occlusion and global illumination should run together in one pass, because both trace the same screen-space neighbourhood: one pass avoids doing that work twice.

Current state: SSGI runs as a separate pass on top of the game's GTAO. The combined AO and GI pass is not built yet.

## Skylighting

(To be written.)
