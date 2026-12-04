# AC9 Cloth Sim

[日本語](README.md)

> **This fork adds Cloud GPU (Modal).** It runs the add-on's unchanged NVIDIA solver on a rented GPU in your own
> [Modal](https://modal.com) workspace, so you can simulate on a Mac (Apple Silicon) or a Linux machine without an
> NVIDIA GPU. In the add-on preferences, set **Compute** to **Cloud GPU (Modal)**, paste a Modal token, pick a GPU
> and press **Connect**. Simulate then runs in the cloud (the usual Live calculation) and is billed to your Modal
> account per second; pulling the cloth (Ctrl+drag) answers after a short network delay. Accurate (Experimental) still
> needs a local NVIDIA GPU. Builds: `ac9_cloth_sim/tools/build_cloud_release.py`.
> Everything else is [openfashion-labs/ac9_cloth_sim](https://github.com/openfashion-labs/ac9_cloth_sim), GPL-3.0-or-later.

A Blender add-on for making garments while moving between 2D patterns and 3D clothes.
Draw patterns, sew them together, dress an avatar, and check the silhouette and drape with a physics simulation.
You can also start from existing patterns (BOM.xml, DXF) or a mesh with UV seams.

**[User guide (English)](https://openfashion-labs.github.io/ac9_cloth_sim/) · [説明書（日本語）](https://openfashion-labs.github.io/ac9_cloth_sim/ja/)**

## Requirements and development status

Windows 64-bit / Blender 5.2 / NVIDIA GeForce RTX 20, 30, 40 or 50 series.
See the user guide for detailed requirements and the scope of GPU verification.

This is alpha software. Features and controls may change. Saved .blend files may not open in a later version.

## Installation

**[Installation steps (user guide)](https://openfashion-labs.github.io/ac9_cloth_sim/installation/)** — drag the button on the [Installation links](https://openfashion-labs.github.io/ac9_cloth_sim/installation/) into Blender. The user guide covers the first-time steps, adding the physics engine, and manual ZIP installation.

## Help

See the user guide for usage and troubleshooting. Report bugs through [Issues](https://github.com/openfashion-labs/ac9_cloth_sim/issues).

## License

The add-on itself is free, including commercial use, under [GPL-3.0-or-later](LICENSE). Copyright (C) 2026 OpenFashion.
Modified Newton components use [Apache-2.0](ac9_cloth_sim/solver/newton_patch/LICENSE) ([NOTICE](ac9_cloth_sim/solver/newton_patch/NOTICE)).
Third-party components retain their respective terms; see [THIRD_PARTY_NOTICES.txt](ac9_cloth_sim/THIRD_PARTY_NOTICES.txt).
The bundled avatar is [CC0 1.0](ac9_cloth_sim/avatar_LICENSE.txt).
