#if canImport(Metal)
import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinComputeRasteriser

// Guards on the slot pool's behaviour at its edges: slots reused while a frame
// is in flight, side buffers when the pool grows, a pool that cannot be
// allocated, and the CPU mirror after a GPU pack.

private let frameSize = 64

private func frontCamera(context: Context) -> PerspectiveCamera {
    let camera = PerspectiveCamera(context: context, position: SIMD3<Float>(0, 0, 5), near: 0.1, far: 100, fov: 45)
    camera.lookAt(target: .zero)
    return camera
}

/// A small random cloud around `centre`, in one batch.
private func blob(centre: SIMD3<Float>, color: SIMD4<Float>, seed: UInt64) -> PackedPointCloud {
    var generator = SeededGenerator(seed: seed)
    let positions = (0 ..< 400).map { _ in
        centre + 0.4 * SIMD3<Float>(generator.next(in: -1 ... 1), generator.next(in: -1 ... 1), generator.next(in: -1 ... 1))
    }
    return PackedPointCloudFixtures.pack(positions: positions, colors: positions.map { _ in color })
}

/// Adds every batch of `packed` to `cloud` the way a streaming source does.
private func add(_ packed: PackedPointCloud, to cloud: ComputeRasteriserPointCloud, commit: Bool) -> [Int] {
    cloud.addBatches(
        positionsXYZLow: Data(bytes: packed.xyzLow, count: packed.xyzLow.count * 4),
        positionsXYZMed: Data(bytes: packed.xyzMed, count: packed.xyzMed.count * 4),
        positionsXYZHigh: Data(bytes: packed.xyzHigh, count: packed.xyzHigh.count * 4),
        colors: Data(bytes: packed.colors, count: packed.colors.count * 4),
        levels: Data(packed.levels),
        batches: packed.batches,
        commit: commit
    )
}

/// Waits briefly for a condition that a Metal completion handler brings about.
private func eventually(_ condition: () -> Bool) -> Bool {
    for _ in 0 ..< 200 {
        if condition() { return true }
        usleep(5000)
    }
    return condition()
}

// A streaming tick frees a chunk's slot and uploads another chunk while the
// previous frame may not have run yet. If the new chunk took the freed slot,
// that frame would decode the new points against the old chunk's bounds until
// the batch table is committed at the end of the tick. Here the frame is held
// back until exactly that moment, and must still show the old chunk intact.
@Test func slotFreedUnderAnInFlightFrameIsNotRefilled() throws {
    let context = try makeReferenceContext()
    let left = blob(centre: SIMD3<Float>(-0.8, 0, 0), color: SIMD4<Float>(1, 0, 0, 1), seed: 1)
    let right = blob(centre: SIMD3<Float>(0.8, 0.3, 0), color: SIMD4<Float>(0, 0, 1, 1), seed: 2)

    let cloud = ComputeRasteriserPointCloud(
        context: context,
        capacity: ComputeRasteriserCapacity(maxResidentBatches: 2, pointsPerBatch: 512)
    )
    let scene = ReferenceScene(
        context: context, cloud: cloud, camera: frontCamera(context: context), size: frameSize,
        configuration: referenceConfiguration(mode: .highQualityAverage)
    )
    let queue = try #require(context.device.makeCommandQueue())

    let leftSlots = add(left, to: cloud, commit: true)
    let leftOnly = try scene.renderRGBA()
    #expect(leftOnly.contains(255), "the first chunk should be visible")

    let held = try scene.encodeFrame(on: queue)
    cloud.removeBatches(slots: leftSlots, commit: false)
    #expect(cloud.reclaimingSlotCount == 1)
    #expect(cloud.freeSlotCount == 1)
    let rightSlots = add(right, to: cloud, commit: false)
    #expect(rightSlots != leftSlots, "the freed slot was refilled while a frame could still read it")

    held.commit()
    held.waitUntilCompleted()
    let heldFrame = try scene.readOutputRGBA(on: queue)
    let diff = mismatches(heldFrame, leftOnly, width: frameSize * 4)
    #expect(diff.count == 0, "frame encoded before the swap changed at \(diff.count) bytes: \(diff.sample)")

    // Once that frame has run, the slot is free again.
    #expect(eventually { cloud.reclaimingSlotCount == 0 })
    #expect(cloud.freeSlotCount == 1)
}

@Test func freedSlotIsReusedAtOnceWhenNoFrameIsInFlight() throws {
    let context = try makeReferenceContext()
    let chunk = blob(centre: .zero, color: SIMD4<Float>(1, 1, 1, 1), seed: 3)
    let cloud = ComputeRasteriserPointCloud(
        context: context,
        capacity: ComputeRasteriserCapacity(maxResidentBatches: 2, pointsPerBatch: 512)
    )
    let slots = add(chunk, to: cloud, commit: true)
    cloud.removeBatches(slots: slots)
    #expect(cloud.reclaimingSlotCount == 0)
    #expect(cloud.freeSlotCount == 2)
    #expect(add(chunk, to: cloud, commit: true) == slots)
}

@Test func sideBuffersAreDroppedWhenThePoolGrows() throws {
    let context = try makeReferenceContext()
    let small = blob(centre: .zero, color: SIMD4<Float>(1, 1, 1, 1), seed: 4)
    let cloud = ComputeRasteriserPointCloud(context: context, packed: small)
    cloud.displacementBuffer = cloud.makeDisplacementBuffer()
    cloud.tintBuffer = cloud.makeTintBuffer()
    let camera = frontCamera(context: context)
    cloud.prevDisplacementBuffers[ObjectIdentifier(camera)] = cloud.makeDisplacementBuffer()
    let oldLength = try #require(cloud.displacementBuffer?.length)

    cloud.replacePackedPointCloud(PackedPointCloudFixtures.cubeGrid(pointsPerAxis: 24))

    #expect(cloud.capacity.maxResidentPoints * 16 > oldLength, "the pool should have grown")
    #expect(cloud.displacementBuffer == nil)
    #expect(cloud.tintBuffer == nil)
    #expect(cloud.prevDisplacementBuffers.isEmpty)
    #expect(cloud.makeDisplacementBuffer()?.length == cloud.capacity.maxResidentPoints * 16)
}

@Test func poolThatCannotBeAllocatedReportsWhy() throws {
    let context = try makeReferenceContext()
    // More points than a 32-bit point index can address.
    let capacity = ComputeRasteriserCapacity(maxResidentBatches: 70_000, pointsPerBatch: 65_535)
    let cloud = ComputeRasteriserPointCloud(context: context, capacity: capacity)

    let failure = try #require(cloud.allocationFailure)
    #expect(failure.requestedPoints == capacity.maxResidentPoints)
    #expect(failure.description.contains("32-bit"))
    #expect(cloud.freeSlotCount == 0)
    #expect(cloud.xyzLowBuffer == nil && cloud.xyzMedBuffer == nil && cloud.xyzHighBuffer == nil)
    #expect(cloud.colorsBuffer == nil && cloud.levelsBuffer == nil)

    cloud.clearAllBatches()
    #expect(cloud.freeSlotCount == 0, "clearing must not hand out slots that have no storage")

    #expect(ComputeRasteriserPointCloud(
        context: context, capacity: ComputeRasteriserCapacity(maxResidentBatches: 4, pointsPerBatch: 16)
    ).allocationFailure == nil)
}

// A point discarded by a negative tint alpha draws nothing, so it must not
// claim the pixel's depth and hide the point behind it.
@Test func tintDiscardedPointDoesNotHideWhatIsBehindIt() throws {
    let context = try makeReferenceContext()
    let camera = frontCamera(context: context)
    let positions = [SIMD3<Float>(0.01, 0.01, 0.5), SIMD3<Float>(0.01, 0.01, -0.5)]
    let packed = PackedPointCloudFixtures.pack(
        positions: positions,
        colors: [SIMD4<Float>(0, 1, 0, 1), SIMD4<Float>(1, 0, 0, 1)]
    )
    let projected = NearestPointCPUReference.projectedPoints(
        packed: packed, width: frameSize, height: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix
    )
    try #require(projected.count == 2 && projected[0].pixelIndex == projected[1].pixelIndex, "both points must share a pixel")
    let pixel = projected[0].pixelIndex
    let front = try #require(packed.sourceIndices.firstIndex(of: 0))

    var configuration = referenceConfiguration(mode: .highQualityAverage)
    configuration.applyTint = true
    let scene = ReferenceScene(context: context, packed: packed, camera: camera, size: frameSize, configuration: configuration)

    let tints = try #require(scene.cloud.makeTintBuffer(storage: .shared))
    memset(tints.contents(), 0, tints.length)
    scene.cloud.tintBuffer = tints

    // Untinted, the green front point wins the pixel.
    var image = try scene.renderRGBA()
    #expect(Array(image[pixel * 4 ..< pixel * 4 + 4]) == [0, 255, 0, 255])

    tints.contents().bindMemory(to: SIMD4<Float>.self, capacity: 2)[front] = SIMD4<Float>(0, 0, 0, -1)
    image = try scene.renderRGBA()
    #expect(Array(image[pixel * 4 ..< pixel * 4 + 4]) == [255, 0, 0, 255], "the red point behind the discarded one should show")
}

// A GPU pack writes each batch's bounds straight into the batch table; the CPU
// mirror has to pick them up before it is next flushed, or the flush writes
// its own zero bounds over them.
@Test func gpuPackedBoundsSurviveALaterFlush() throws {
    let context = try makeReferenceContext()
    let device = context.device
    let grid = PackedPointCloudFixtures.cubeGrid(pointsPerAxis: 40)
    let positions = grid.orderedPositions
    let colors = positions.map { SIMD4<Float>($0 + 0.5, 1) }
    let positionBuffer = positions.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    let colorBuffer = colors.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }

    let packer = try GPUPacker(context: context)
    let cloud = ComputeRasteriserPointCloud(
        context: context,
        capacity: ComputeRasteriserCapacity(maxResidentBatches: 8, pointsPerBatch: computeRasteriserThreadsPerGroup * 80)
    )
    let queue = try #require(device.makeCommandQueue())
    let commandBuffer = try #require(queue.makeCommandBuffer())
    packer.pack(positions: positionBuffer, colors: colorBuffer, count: positions.count, into: cloud, commandBuffer: commandBuffer)
    // Handlers run in the order they were added, so this one fires after the
    // packer's own.
    let completed = DispatchSemaphore(value: 0)
    commandBuffer.addCompletedHandler { _ in completed.signal() }
    commandBuffer.commit()
    completed.wait()
    #expect(cloud.residentBatchCount >= 3)

    let table = try #require(cloud.batchesBuffer).contents().bindMemory(to: RasterBatch.self, capacity: cloud.batchCount)
    let before = table[1]
    #expect(before.maxX > before.minX, "the GPU pack should have written real bounds")

    // Freeing slots 0 and 2 flushes the mirror for the whole range 0...2.
    cloud.removeBatches(slots: [0, 2])
    let after = table[1]
    #expect(after.state == 1)
    #expect(SIMD3<Float>(after.minX, after.minY, after.minZ) == SIMD3<Float>(before.minX, before.minY, before.minZ))
    #expect(SIMD3<Float>(after.maxX, after.maxY, after.maxZ) == SIMD3<Float>(before.maxX, before.maxY, before.maxZ))
    #expect(after.numPoints == before.numPoints)
}
#endif
