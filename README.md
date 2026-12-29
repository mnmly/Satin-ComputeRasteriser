# Satin Compute Rasteriser

Satin Compute Rasteriser is a Swift package that ports the batch-oriented point-cloud compute rasterization path from Markus Schuetz's `compute_rasterizer` to Satin and Metal.

The current implementation focuses on the latest practical LAS/HQS path from the upstream repository, not every historical OpenGL/CUDA/VR/LOD variation. The default mode renders packed point clouds through a compute pipeline:

1. Clear per-pixel accumulation storage.
2. Run a batch-based depth pass.
3. Run a color accumulation pass.
4. Resolve accumulated color into a texture.
5. Composite the texture through Satin.

Satin uses reverse Z, so this port uses reverse-Z-compatible depth storage and `atomic_max` rather than copying the upstream OpenGL `atomicMin(floatBitsToInt(pos.w))` path literally.

There is also a CUDA-inspired `.nearestPoint` mode that writes reverse-Z per-pixel depth, resolves the matching point index in a second pass, and fetches color directly from the source point index. That path is separate from the HQS averaging path and is the baseline for future SIMD-group/tile-local optimization work.

## Status

Implemented:

- Swift package library targets: `SatinComputeRasteriser` (core) and
  `SatinComputeRasteriserStreaming` (SwiftPDAL/COPC glue)
- Packed point-cloud data model
- Deterministic fixture generation
- PLY point-cloud loading for `x/y/z` plus optional `red/green/blue`
- GPU batch culling + indirect dispatch, clear, depth, color, resolve,
  and optional hole-fill Metal compute passes
- CUDA-inspired nearest-point Metal mode with portable 32-bit atomics
- Distance-based and world-space point sizing for both HQS and nearest modes
- Continuous LOD (CLOD) with per-batch precision selection and dither
- Out-of-core streaming from COPC files via a slot pool, paged by an
  external source (SwiftPDAL's `CopcStreamingPointCloudSource`)
- Per-point displacement (`DisplacementPass`) and per-point color tint
  (`TintPass`)
- Satin integration through `Object`, `ComputeProcessor`, and `PostProcessor`
- macOS + iOS example app in `Examples/SatinComputeRasteriserApp`

Not implemented yet:

- Full CUDA path parity
- Potree node LOD path (use COPC instead)
- VR paths
- Bounding-box debug rendering
- NVIDIA subgroup partitioning optimization

## Requirements

- macOS 15 or newer, or iOS 17 or newer
- Xcode with Metal tooling
- Swift 6 package toolchain

Both `SatinComputeRasteriser` and `SatinComputeRasteriserStreaming` build for
macOS and iOS (device + simulator). The streaming target's COPC/PDAL slices
ship via [SwiftPDAL 1.33.0+](https://github.com/mnmly/SwiftPDAL/releases/tag/1.33.0).

The package depends on Satin:

```swift
.package(url: "https://github.com/Fabric-Project/Satin", branch: "feature/2.0")
```

## Build and Test

Run the package tests:

```sh
swift test
```

Build the example app:

```sh
xcodebuild \
  -project Examples/SatinComputeRasteriserApp/SatinComputeRasteriserApp.xcodeproj \
  -scheme SatinComputeRasteriserApp \
  -destination platform=macOS \
  -derivedDataPath Examples/SatinComputeRasteriserApp/.build/xcode \
  CODE_SIGNING_ALLOWED=NO \
  build
```

`CODE_SIGNING_ALLOWED=NO` is useful for command-line verification. A normal Xcode GUI build can use the signing settings in the project.

## Example App

The example app lives outside the package manifest:

```text
Examples/SatinComputeRasteriserApp/SatinComputeRasteriserApp.xcodeproj
```

Run without arguments to render the built-in cube-grid fixture.

Run with a PLY file:

```sh
Examples/SatinComputeRasteriserApp/.build/xcode/Build/Products/Debug/SatinComputeRasteriserApp.app/Contents/MacOS/SatinComputeRasteriserApp \
  --ply /path/to/point-cloud.ply
```

Start in nearest-point mode:

```sh
Examples/SatinComputeRasteriserApp/.build/xcode/Build/Products/Debug/SatinComputeRasteriserApp.app/Contents/MacOS/SatinComputeRasteriserApp \
  --mode nearest
```

The app also has an `Open PLY` button using SwiftUI `fileImporter`.

Supported PLY input:

- `format ascii 1.0`
- `format binary_little_endian 1.0`
- vertex properties `x`, `y`, `z`
- optional color properties `red`, `green`, `blue`
- color aliases `r`, `g`, `b`, `diffuse_red`, `diffuse_green`, `diffuse_blue`

Unsupported for now:

- binary big-endian PLY
- list properties in the vertex element
- faces/meshes
- Gaussian splat-specific PLY attributes

## Attribution

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream license notices and research citations.

## API

See [API.md](API.md) for integration details.
