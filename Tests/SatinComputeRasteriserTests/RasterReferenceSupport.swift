#if canImport(Metal)
import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinComputeRasteriser

// Shared plumbing for tests that compare a whole GPU frame with the CPU
// reference (`NearestPointCPUReference`).
//
// The reference and the shaders do the same arithmetic, but not bit for bit:
// the GPU may fuse a multiply-add or divide by a reciprocal. A point sitting
// on a pixel boundary, or two points in one pixel at almost the same depth,
// can therefore resolve differently for reasons that are not bugs. Rather than
// loosen the comparison, `ReferenceFixture.settle` removes those points from
// the fixture, so every remaining pixel has one right answer and the frames
// are compared exactly.

func makeReferenceContext() throws -> Context {
    let device = try #require(MTLCreateSystemDefaultDevice(), "test requires a Metal device")
    return Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm)
}

/// One-pixel points, no LOD, no culling: the configuration the CPU reference models.
func referenceConfiguration(
    mode: ComputeRasteriserMode,
    depthTolerance: Float = 0.01,
    backgroundColor: SIMD4<Float> = SIMD4<Float>(0, 0, 0, 1)
) -> ComputeRasteriserConfiguration {
    ComputeRasteriserConfiguration(
        mode: mode,
        depthTolerance: depthTolerance,
        backgroundColor: backgroundColor,
        enableFrustumCulling: false,
        enableCLOD: false,
        enableLODDither: false,
        holeFillIterations: 0,
        pointSizeMode: .screenSpace,
        minimumPointSize: 1,
        maximumPointSize: 1,
        pointSizeScale: 1
    )
}

/// Deterministic uniform values in `[0, 1)` (SplitMix64).
struct SeededGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func nextUnit() -> Float {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return Float(z >> 40) / Float(1 << 24)
    }

    mutating func next(in range: ClosedRange<Float>) -> Float {
        range.lowerBound + (range.upperBound - range.lowerBound) * nextUnit()
    }
}

enum ReferenceFixture {
    /// Distance, in pixels, a point must keep from every pixel boundary.
    static let pixelMargin: Float = 0.1
    /// Relative depth difference below which two values count as the same.
    static let depthMargin: Float = 1e-4

    /// Packs `positions`, dropping points until none of the remainder can
    /// resolve differently on the GPU and the CPU for this view: none within
    /// `pixelMargin` of a pixel boundary, none within `depthMargin` of its
    /// pixel's front-most depth, and (when `depthTolerance` is given) none
    /// within `depthMargin` of the colour pass's tolerance cut-off.
    ///
    /// Dropping a point can move a batch's bounds and so re-quantise its
    /// neighbours, which is why this repacks and rechecks until nothing more
    /// is dropped.
    static func settle(
        positions: [SIMD3<Float>],
        colors: [SIMD4<Float>],
        pointsPerBatch: Int,
        size: Int,
        camera: Camera,
        depthTolerance: Float? = nil
    ) throws -> PackedPointCloud {
        var positions = positions
        var colors = colors

        for _ in 0 ..< 32 {
            let packed = PackedPointCloudFixtures.pack(positions: positions, colors: colors, pointsPerBatch: pointsPerBatch)
            let projected = NearestPointCPUReference.projectedPoints(
                packed: packed, width: size, height: size,
                viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix
            )

            var dropped = Set<Int>()
            var frontDepth: [Int: Float] = [:]
            for point in projected {
                let fraction = point.pixelPosition - point.pixelPosition.rounded(.down)
                if simd_reduce_min(fraction) < pixelMargin || simd_reduce_max(fraction) > 1 - pixelMargin {
                    dropped.insert(Int(packed.sourceIndices[Int(point.pointIndex)]))
                } else {
                    frontDepth[point.pixelIndex] = max(frontDepth[point.pixelIndex] ?? 0, point.ndcZ)
                }
            }
            for point in projected {
                let source = Int(packed.sourceIndices[Int(point.pointIndex)])
                guard !dropped.contains(source), let front = frontDepth[point.pixelIndex], point.ndcZ < front else { continue }
                if point.ndcZ > front * (1 - depthMargin) {
                    dropped.insert(source)
                } else if let depthTolerance, abs(point.ndcZ - front * (1 - depthTolerance)) < front * depthMargin {
                    dropped.insert(source)
                }
            }

            if dropped.isEmpty { return packed }
            let kept = positions.indices.filter { !dropped.contains($0) }
            positions = kept.map { positions[$0] }
            colors = kept.map { colors[$0] }
        }
        Issue.record("fixture did not settle")
        throw FixtureError.unsettled
    }

    enum FixtureError: Error { case unsettled }
}

/// A rasteriser with one cloud and a square viewport, plus the readbacks the
/// reference tests need.
struct ReferenceScene {
    let context: Context
    let rasteriser: ComputeRasteriser
    let cloud: ComputeRasteriserPointCloud
    let camera: Camera
    let size: Int

    init(context: Context, packed: PackedPointCloud, camera: Camera, size: Int, configuration: ComputeRasteriserConfiguration) {
        self.init(
            context: context,
            cloud: ComputeRasteriserPointCloud(context: context, packed: packed, label: "reference-cloud"),
            camera: camera, size: size, configuration: configuration
        )
    }

    init(context: Context, cloud: ComputeRasteriserPointCloud, camera: Camera, size: Int, configuration: ComputeRasteriserConfiguration) {
        self.context = context
        self.camera = camera
        self.size = size
        self.cloud = cloud
        rasteriser = ComputeRasteriser(context: context, label: "ReferenceTest")
        rasteriser.configuration = configuration
        _ = rasteriser.addPointCloud(cloud)
        rasteriser.resize(size: (Float(size), Float(size)))
    }

    /// Renders the configured mode and returns the output texture as RGBA8,
    /// row 0 at the top.
    func renderRGBA() throws -> [UInt8] {
        let queue = try #require(context.device.makeCommandQueue())

        // A few frames absorb first-frame pipeline-compile latency.
        for _ in 0 ..< 3 {
            let commandBuffer = try encodeFrame(on: queue)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
        }
        return try readOutputRGBA(on: queue)
    }

    /// Encodes one frame and returns its command buffer uncommitted, so a
    /// test can change the cloud between encoding and execution.
    func encodeFrame(on queue: MTLCommandQueue) throws -> MTLCommandBuffer {
        let commandBuffer = try #require(queue.makeCommandBuffer())
        rasteriser.update(
            renderContext: context, camera: camera,
            viewport: SIMD4<Float>(0, 0, Float(size), Float(size)), index: 0
        )
        rasteriser.encode(commandBuffer)
        return commandBuffer
    }

    /// The output texture of the last completed frame as RGBA8, row 0 at the top.
    func readOutputRGBA(on queue: MTLCommandQueue) throws -> [UInt8] {
        let device = context.device
        let output = try #require(rasteriser.outputTexture, "rasteriser produced no output texture")
        let bytesPerRow = size * 4
        let readback = try #require(device.makeBuffer(length: bytesPerRow * size, options: .storageModeShared))
        let commandBuffer = try #require(queue.makeCommandBuffer())
        let blit = try #require(commandBuffer.makeBlitCommandEncoder())
        blit.copy(
            from: output,
            sourceSlice: 0, sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: size, height: size, depth: 1),
            to: readback,
            destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: bytesPerRow * size
        )
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let bytes = readback.contents().bindMemory(to: UInt8.self, capacity: bytesPerRow * size)
        return Array(UnsafeBufferPointer(start: bytes, count: bytesPerRow * size))
    }

    /// The winning point index of every pixel (`UInt32.max` where empty), row 0
    /// at the top.
    func nearestIndices() throws -> [UInt32] {
        let staging = try #require(
            rasteriser.readNearestIndices(rows: 0 ... size - 1, in: cloud, camera: camera),
            "nearest-index readback failed"
        )
        let values = staging.contents().bindMemory(to: UInt32.self, capacity: size * size)
        return Array(UnsafeBufferPointer(start: values, count: size * size))
    }
}

/// Number of positions at which `a` and `b` differ, with the first few spelled
/// out for the failure message.
func mismatches<T: Equatable>(_ a: [T], _ b: [T], width: Int) -> (count: Int, sample: String) {
    var count = a.count == b.count ? 0 : 1
    var sample: [String] = a.count == b.count ? [] : ["lengths \(a.count) vs \(b.count)"]
    for index in 0 ..< min(a.count, b.count) where a[index] != b[index] {
        count += 1
        if sample.count < 5 {
            sample.append("(\(index % width), \(index / width)): \(a[index]) vs \(b[index])")
        }
    }
    return (count, sample.joined(separator: "; "))
}
#endif
