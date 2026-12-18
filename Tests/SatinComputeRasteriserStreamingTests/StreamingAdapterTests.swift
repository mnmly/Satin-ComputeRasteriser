import Foundation
import Metal
import Satin
import simd
import Testing
import SwiftPDAL
@testable import SatinComputeRasteriser
@testable import SatinComputeRasteriserStreaming

/// A scripted source: hands the adapter whatever deltas the test queues.
private final class ScriptedSource: StreamingPointCloudSource, @unchecked Sendable {
    let info = StreamingSourceInfo(
        bounds: Bounds(min: .zero, max: SIMD3<Float>(repeating: 1)),
        originShift: .zero,
        totalPoints: 0,
        maxDepth: 4,
        pointsPerBatch: 8,
        bytesPerPoint: 17,
        availableDimensions: []
    )
    var queued: [StreamingUpdate] = []
    private(set) var submits = 0

    func submit(view: StreamingCameraView) { submits += 1 }
    func setBudget(_ bytes: Int) {}
    func pollLatest() -> StreamingUpdate? { queued.isEmpty ? nil : queued.removeFirst() }
    func nextUpdate() async -> StreamingUpdate? { pollLatest() }
    func cancel(_ chunkIDs: [ChunkID]) {}
    func close() {}
}

/// A chunk of `batchCount` full 8-point batches.
private func chunk(_ id: ChunkID, batchCount: Int = 1) -> ResidentChunk {
    let points = batchCount * 8
    let batches = (0 ..< batchCount).map { index in
        StreamingRasterBatch(
            state: 1, min: .zero, max: SIMD3<Float>(repeating: 1),
            numPoints: 8, firstPoint: UInt32(index * 8), fileIndex: 0
        )
    }
    return ResidentChunk(
        id: id, batches: batches,
        xyzLow: Data(count: points * 4), xyzMed: Data(count: points * 4), xyzHigh: Data(count: points * 4),
        colors: Data(count: points * 4), levels: Data(count: points)
    )
}

private func makeAdapter(slots: Int) throws -> (ScriptedSource, ComputeRasteriserPointCloud, StreamingAdapter, PerspectiveCamera) {
    let device = try #require(MTLCreateSystemDefaultDevice(), "test requires a Metal device")
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm)
    let source = ScriptedSource()
    let cloud = ComputeRasteriserPointCloud(
        context: context,
        capacity: ComputeRasteriserCapacity(maxResidentBatches: slots, pointsPerBatch: 8)
    )
    let camera = PerspectiveCamera(context: context, position: SIMD3<Float>(0, 0, 5), near: 0.1, far: 100, fov: 45)
    return (source, cloud, StreamingAdapter(source: source, cloud: cloud), camera)
}

private let viewport = SIMD2<Float>(640, 480)

// A source re-publishing a chunk that is already resident (or already queued)
// must not take a second set of slots: the adapter keeps one slot record per
// chunk, so the first set would be stranded until the pool filled up.
@Test func republishedChunkDoesNotLeakSlots() throws {
    let (source, cloud, adapter, camera) = try makeAdapter(slots: 16)
    let a = ChunkID(depth: 1, x: 0, y: 0, z: 0)

    // Twice in one delta, then once more in a later one.
    source.queued = [
        StreamingUpdate(added: [chunk(a, batchCount: 3), chunk(a, batchCount: 3)], removed: []),
        StreamingUpdate(added: [chunk(a, batchCount: 3)], removed: []),
    ]
    adapter.update(camera: camera, viewport: viewport)
    adapter.update(camera: camera, viewport: viewport)
    #expect(adapter.residentChunks == 1)
    #expect(adapter.pendingUploadCount == 0)
    #expect(cloud.freeSlotCount == 16 - 3)

    source.queued = [StreamingUpdate(added: [], removed: [a])]
    adapter.update(camera: camera, viewport: viewport)
    #expect(adapter.residentChunks == 0)
    #expect(cloud.freeSlotCount == 16)
}

@Test func evictedThenReadmittedChunkIsUploadedAgain() throws {
    let (source, cloud, adapter, camera) = try makeAdapter(slots: 16)
    let a = ChunkID(depth: 1, x: 0, y: 0, z: 0)
    source.queued = [
        StreamingUpdate(added: [chunk(a, batchCount: 2)], removed: []),
        StreamingUpdate(added: [chunk(a, batchCount: 2)], removed: [a]),
    ]
    adapter.update(camera: camera, viewport: viewport)
    adapter.update(camera: camera, viewport: viewport)
    #expect(adapter.residentChunks == 1)
    #expect(cloud.freeSlotCount == 16 - 2)
}

@Test func uploadsStopAtThePointBudgetButAlwaysMakeProgress() throws {
    let (source, _, adapter, camera) = try makeAdapter(slots: 64)
    let chunks = (0 ..< 6).map { chunk(ChunkID(depth: 2, x: $0, y: 0, z: 0), batchCount: 2) }
    source.queued = [StreamingUpdate(added: chunks, removed: [])]

    // 16 points per chunk: a 40-point budget admits three per tick (the third
    // starts under budget), and a budget below one chunk still admits one.
    adapter.maxPointUploadsPerTick = 40
    adapter.update(camera: camera, viewport: viewport)
    #expect(adapter.residentChunks == 3)
    adapter.maxPointUploadsPerTick = 1
    adapter.update(camera: camera, viewport: viewport)
    #expect(adapter.residentChunks == 4)
    #expect(adapter.pendingUploadCount == 2)
}

@Test func streamedBatchesCarryTheirOctreeDepth() throws {
    let (source, cloud, adapter, camera) = try makeAdapter(slots: 8)
    source.queued = [StreamingUpdate(added: [chunk(ChunkID(depth: 3, x: 1, y: 2, z: 3))], removed: [])]
    adapter.update(camera: camera, viewport: viewport)

    let batches = try #require(cloud.batchesBuffer).contents()
        .bindMemory(to: RasterBatch.self, capacity: cloud.batchCount)
    let resident = (0 ..< cloud.batchCount).map { batches[$0] }.filter { $0.state != 0 }
    #expect(resident.count == 1)
    #expect(resident.first?.additiveLODDepth == 3)
}

// Every submit drops the source's settled flag until its driver next ticks, so
// an unchanged view must not be resubmitted each frame.
@Test func unchangedViewIsSubmittedOnce() throws {
    let (source, _, adapter, camera) = try makeAdapter(slots: 8)
    for _ in 0 ..< 5 { adapter.update(camera: camera, viewport: viewport) }
    #expect(source.submits == 1)
    camera.position = SIMD3<Float>(0, 0, 6)
    adapter.update(camera: camera, viewport: viewport)
    #expect(source.submits == 2)
}
