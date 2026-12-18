#if canImport(Metal)
import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinComputeRasteriser

// `ComputeRasteriserConfiguration.maxPointsPerPixel` thins batches in the cull
// pass. These tests read the cull pass's own output (which batches survived
// and with what LOD threshold) rather than pixels, so they pin the decision
// itself: off by default, thins a dense batch, leaves a sparse one alone, and
// for additive-LOD batches skips a layer whose ancestors already saturate.

private struct CullOutcome {
    var visibleBatches = 0
    var iteratedPoints = 0
    /// Expected survivors of the per-point dither test.
    var keptPoints = 0.0
}

/// A dense lattice in [-0.5, 0.5]^3: ~110k points, far more than the pixels it
/// covers in a small viewport.
private func denseCube(pointsPerAxis n: Int = 48) -> PackedPointCloud {
    var positions: [SIMD3<Float>] = []
    positions.reserveCapacity(n * n * n)
    for z in 0 ..< n {
        for y in 0 ..< n {
            for x in 0 ..< n {
                positions.append(SIMD3<Float>(Float(x), Float(y), Float(z)) / Float(n - 1) - 0.5)
            }
        }
    }
    let colors = [SIMD4<Float>](repeating: SIMD4<Float>(1, 1, 1, 1), count: positions.count)
    return PackedPointCloudFixtures.pack(positions: positions, colors: colors)
}

private func cull(
    _ packed: PackedPointCloud,
    maxPointsPerPixel: Float,
    cameraDistance: Float = 6,
    size: Int = 128
) throws -> CullOutcome {
    let device = try #require(MTLCreateSystemDefaultDevice(), "test requires a Metal device")
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm)
    let queue = try #require(device.makeCommandQueue())

    let cloud = ComputeRasteriserPointCloud(context: context, packed: packed, label: "density-cap")
    let rasteriser = ComputeRasteriser(context: context, label: "DensityCapTest")
    rasteriser.configuration = ComputeRasteriserConfiguration(maxPointsPerPixel: maxPointsPerPixel)
    _ = rasteriser.addPointCloud(cloud)
    rasteriser.resize(size: (Float(size), Float(size)))
    let viewport = SIMD4<Float>(0, 0, Float(size), Float(size))

    let camera = PerspectiveCamera(
        context: context, position: SIMD3<Float>(0, 0, cameraDistance), near: 0.1, far: 100, fov: 45
    )
    camera.lookAt(target: .zero)

    for _ in 0 ..< 3 {
        let commandBuffer = try #require(queue.makeCommandBuffer())
        rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)
        rasteriser.encode(commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    let counter = try #require(cloud.cullCounterBuffer)
    let visible = try #require(cloud.visibleBatchesBuffer)
    let counterCopy = try #require(device.makeBuffer(length: counter.length, options: .storageModeShared))
    let visibleCopy = try #require(device.makeBuffer(length: visible.length, options: .storageModeShared))
    let commandBuffer = try #require(queue.makeCommandBuffer())
    let blit = try #require(commandBuffer.makeBlitCommandEncoder())
    blit.copy(from: counter, sourceOffset: 0, to: counterCopy, destinationOffset: 0, size: counter.length)
    blit.copy(from: visible, sourceOffset: 0, to: visibleCopy, destinationOffset: 0, size: visible.length)
    blit.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()

    var outcome = CullOutcome()
    outcome.visibleBatches = Int(counterCopy.contents().load(as: UInt32.self))
    let batches = visibleCopy.contents().bindMemory(to: VisibleBatch.self, capacity: outcome.visibleBatches)
    for index in 0 ..< outcome.visibleBatches {
        let visibleBatch = batches[index]
        outcome.iteratedPoints += Int(visibleBatch.activePoints)
        let cumulative = packed.batches[Int(visibleBatch.batchIndex)].lodCumulativeCounts
        var below = 0
        for level in 0 ..< 8 {
            let inLevel = Int(cumulative[level]) - below
            below = Int(cumulative[level])
            let fraction = min(max(visibleBatch.lodThreshold - Float(level) + 0.5, 0), 1)
            outcome.keptPoints += Double(inLevel) * Double(fraction)
        }
    }
    return outcome
}

@Test func densityCapIsOffByDefault() {
    #expect(ComputeRasteriserConfiguration().maxPointsPerPixel == 0)
}

@Test func densityCapThinsADenseCloudInProportion() throws {
    let packed = denseCube()
    let uncapped = try cull(packed, maxPointsPerPixel: 0)
    let loose = try cull(packed, maxPointsPerPixel: 8)
    let tight = try cull(packed, maxPointsPerPixel: 2)

    #expect(uncapped.keptPoints > 0)
    // Every batch still contributes: the cap thins, it does not remove.
    #expect(loose.visibleBatches == uncapped.visibleBatches)
    #expect(tight.visibleBatches == uncapped.visibleBatches)
    #expect(loose.keptPoints < uncapped.keptPoints * 0.75,
            "cap 8 kept \(loose.keptPoints) of \(uncapped.keptPoints)")
    // A quarter of the cap keeps about a quarter of the points.
    let ratio = tight.keptPoints / loose.keptPoints
    #expect(ratio > 0.2 && ratio < 0.3, "kept ratio for cap 2 vs 8 was \(ratio)")
    #expect(tight.iteratedPoints <= loose.iteratedPoints)
}

@Test func densityCapLeavesASparseCloudAlone() throws {
    let packed = denseCube(pointsPerAxis: 10)
    // Close enough that 1 000 points spread over far more pixels than that.
    let uncapped = try cull(packed, maxPointsPerPixel: 0, cameraDistance: 2, size: 512)
    let capped = try cull(packed, maxPointsPerPixel: 2, cameraDistance: 2, size: 512)
    #expect(uncapped.keptPoints > 0)
    #expect(capped.keptPoints == uncapped.keptPoints)
}

@Test func additiveLayersShareOneBudget() throws {
    var packed = denseCube()
    let standalone = try cull(packed, maxPointsPerPixel: 2)

    // As the root of an additive hierarchy nothing lies above these batches,
    // so they are capped exactly like standalone ones.
    for index in packed.batches.indices { packed.batches[index].additiveLODDepth = 0 }
    let asRoot = try cull(packed, maxPointsPerPixel: 2)
    #expect(asRoot.visibleBatches == standalone.visibleBatches)
    #expect(abs(asRoot.keptPoints - standalone.keptPoints) < standalone.keptPoints * 0.01)

    // Deep in the hierarchy, batches this dense sit under ancestors that
    // already exceed the budget, so the layer is skipped outright.
    for index in packed.batches.indices { packed.batches[index].additiveLODDepth = 6 }
    let deep = try cull(packed, maxPointsPerPixel: 2)
    #expect(deep.visibleBatches == 0)

    // With the cap off the tag is inert.
    let untouched = try cull(packed, maxPointsPerPixel: 0)
    #expect(untouched.visibleBatches == standalone.visibleBatches)
}

@Test func additiveLODDepthRoundTripsThroughPadding() {
    var batch = RasterBatch(min: .zero, max: .zero, numPoints: 1, firstPoint: 0)
    #expect(batch.additiveLODDepth == nil)
    batch.additiveLODDepth = 0
    #expect(batch.additiveLODDepth == 0)
    #expect(batch.padding7 == 1)
    batch.additiveLODDepth = 9
    #expect(batch.additiveLODDepth == 9)
    batch.additiveLODDepth = nil
    #expect(batch.padding7 == 0)
}
#endif
