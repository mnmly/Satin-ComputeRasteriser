import Foundation
import Satin
import SatinComputeRasteriser
import SwiftPDAL
import simd

/// Bridges a SwiftPDAL `StreamingPointCloudSource` to a
/// `ComputeRasteriserPointCloud` slot pool.
///
/// The renderer package stays free of PDAL/lazperf; this adapter is the
/// glue layer where the streaming driver and the GPU residency pool meet.
/// Per frame: submit the camera view, drain the driver's `(added, removed)`
/// delta, free evicted slots, upload new chunks up to the per-tick caps
/// (``maxChunkUploadsPerTick``, ``maxPointUploadsPerTick``; the remainder
/// carries over to later ticks), and commit once at
/// the end of the tick so a residency churn costs one buffer flush rather
/// than one per chunk.
public final class StreamingAdapter {
    private let source: any StreamingPointCloudSource
    private let cloud: ComputeRasteriserPointCloud
    private var slotsByChunk: [ChunkID: [Int]] = [:]
    /// Newly-streamed chunks awaiting upload, drained ``maxChunkUploadsPerTick``
    /// at a time per ``update(camera:viewport:)`` call. Consumed entries stay
    /// in place behind ``pendingCursor`` and are compacted away lazily, so a
    /// burst drain doesn't pay an O(n) `removeFirst` per chunk.
    private var pendingAdds: [ResidentChunk] = []
    private var pendingCursor: Int = 0
    /// IDs of the unconsumed entries in ``pendingAdds``.
    private var pendingIDs: Set<ChunkID> = []
    /// Points in the unconsumed entries of ``pendingAdds``.
    private var pendingPoints = 0
    /// Whether the last tick could not upload because the slot pool was full.
    private var uploadsBlockedByPool = false
    /// Once this many points are waiting for upload, the adapter stops taking
    /// more from the source. What it leaves behind stays in the source's own
    /// queue, where the source can see it and hold back decoding, and where a
    /// chunk evicted before its turn is dropped off the render thread.
    /// Draining everything every tick instead hid the backlog from the
    /// source: with decoding faster than uploading, thousands of chunks piled
    /// up here and were freed on the render thread when the camera moved.
    private var pendingPointLimit: Int { maxPointUploadsPerTick * 4 }
    /// The view most recently handed to the source. Every `submit` drops the
    /// source's settled flag until its driver next ticks, so resubmitting an
    /// unchanged view each frame would make
    /// `StreamingPointCloudSource.isResidencySettled` flicker for a still camera.
    private var lastSubmittedView: StreamingCameraView?

    /// Number of chunks currently resident in the slot pool.
    public private(set) var residentChunks: Int = 0
    /// Sum of points across resident chunks (mirrors `cloud.pointCount`).
    public private(set) var residentPoints: Int = 0
    /// Chunks that have been drained from the source but not yet uploaded to
    /// the slot pool — the throttle carry-over plus any chunk parked by
    /// back-pressure when the pool was full. The source's residency model
    /// counts these as on-GPU, so a healthy adapter satisfies
    /// `sourceBelievedResident == residentChunks + pendingUploadCount`.
    internal var pendingUploadCount: Int { pendingAdds.count - pendingCursor }
    /// Last non-fatal error surfaced during ``update(camera:viewport:)`` —
    /// typically a "slot pool full" notice when the resident budget is
    /// undersized for what the scorer wants to bring in.
    public private(set) var lastError: String?
    /// Bounds how many newly-streamed chunks are uploaded (memcpy'd to the
    /// GPU slot pool) per ``update(camera:viewport:)`` call. A residency
    /// burst would otherwise upload — and hitch — in a single frame; chunks
    /// past the cap carry over to subsequent ticks. The tick also stops once
    /// ``maxPointUploadsPerTick`` is reached, whichever comes first.
    public var maxChunkUploadsPerTick: Int = 64

    /// Bounds how many points are uploaded per ``update(camera:viewport:)``
    /// call. Upload cost is a memcpy of 17 bytes per point, so this — rather
    /// than the chunk count, which says nothing about chunk size — is what
    /// bounds the time a tick spends on the render thread. The default is
    /// roughly a millisecond of copying; at 60 ticks a second it still moves
    /// tens of millions of points a second, so decode, not upload, sets how
    /// fast a view streams in. At least one chunk is uploaded per tick.
    public var maxPointUploadsPerTick: Int = 500_000

    /// Whether uploaded batches are tagged with their octree depth
    /// (`RasterBatch.additiveLODDepth`), letting
    /// `ComputeRasteriserConfiguration.maxPointsPerPixel` skip fine nodes
    /// whose ancestors already cover the screen densely enough.
    ///
    /// That is only sound while a node's ancestors are resident whenever it
    /// is, which SwiftPDAL guarantees by default
    /// (`StreamingOptions.enforceHierarchyResidency`). Set this to `false`
    /// *before the first update* for a source opened with that option off.
    public var tagsBatchesWithHierarchyDepth: Bool = true

    /// Creates an adapter that owns no resources of its own — it merely
    /// routes data between `source` and `cloud`.
    /// - Parameter source: Streaming driver producing chunked point batches.
    /// - Parameter cloud: Destination renderer holding the GPU slot pool.
    public init(
        source: any StreamingPointCloudSource,
        cloud: ComputeRasteriserPointCloud
    ) {
        self.source = source
        self.cloud = cloud
    }

    /// Forwards a byte budget hint to the underlying source.
    public func setBudget(bytes: Int) { source.setBudget(bytes) }

    /// Per-frame tick. Submits the latest camera view and applies whatever
    /// delta the driver published since the last call. Cheap when nothing
    /// changed (one MTLBlit's worth of work at most).
    /// - Parameter camera: Active scene camera; world position and matrices
    ///   are read to score chunk residency.
    /// - Parameter viewport: Render target size in pixels.
    public func update(camera: Camera, viewport: SIMD2<Float>) {
        // FOV-aware pixelScale derived from the camera's projection matrix
        // — see ``ComputeRasteriserProjection/screenSpacePixelScale(viewportHeight:projectionMatrix:)``.
        // The previous `viewport.y * 0.5` was FOV-blind: a 90° camera and a
        // 10° camera got the same value, so the SwiftPDAL scorer made the
        // same residency decision regardless of zoom.
        let scale = ComputeRasteriserProjection.screenSpacePixelScale(
            viewportHeight: viewport.y,
            projectionMatrix: camera.projectionMatrix
        )
        let view = StreamingCameraView(
            position: camera.worldPosition,
            viewProjection: camera.projectionMatrix * camera.viewMatrix,
            pixelScale: scale
        )
        if view != lastSubmittedView {
            source.submit(view: view)
            lastSubmittedView = view
        }

        // A full pool only drains through the evictions in the next delta, so
        // keep polling then however much is waiting.
        let delta = pendingPoints < pendingPointLimit || uploadsBlockedByPool ? source.pollLatest() : nil
        guard delta != nil || pendingCursor < pendingAdds.count else { return }

        // Evictions first so freed slots are available for the new chunks.
        // Defer the GPU-side flush — one commitBatchUpdates() at the end
        // of the tick covers both the removes and all the adds, instead of
        // re-uploading the full batch mirror per chunk.
        var dirty = false
        if let delta {
            var slotsToFree: [Int] = []
            for id in delta.removed {
                if let slots = slotsByChunk.removeValue(forKey: id) {
                    slotsToFree.append(contentsOf: slots)
                }
            }
            if !delta.removed.isEmpty {
                // The GPU never saw a still-pending add for a chunk that got
                // evicted before its turn — drop it rather than resurrect it.
                // Compact first so the filter only sees unconsumed chunks.
                if pendingCursor > 0 {
                    pendingAdds.removeFirst(pendingCursor)
                    pendingCursor = 0
                }
                let removedIDs = Set(delta.removed)
                pendingAdds.removeAll { removedIDs.contains($0.id) }
                pendingIDs.subtract(removedIDs)
                pendingPoints = pendingAdds.reduce(0) { $0 + $1.totalPointCount }
            }
            if !slotsToFree.isEmpty {
                cloud.removeBatches(slots: slotsToFree, commit: false)
                dirty = true
            }
            // A source can publish a chunk that is already resident or queued
            // (seen with SwiftPDAL on large files). Uploading it again would
            // overwrite the chunk's slot record and strand the slots it
            // already holds — a leak that only ends when the pool is full.
            for chunk in delta.added where slotsByChunk[chunk.id] == nil {
                if pendingIDs.insert(chunk.id).inserted {
                    pendingAdds.append(chunk)
                    pendingPoints += chunk.totalPointCount
                }
            }
        }

        // Upload at most `maxChunkUploadsPerTick` chunks this frame; the rest
        // stay queued and upload on subsequent ticks. Bounds the per-frame
        // main-thread memcpy cost when a residency burst brings in dozens of
        // chunks at once.
        var uploaded = 0
        var uploadedPoints = 0
        uploadsBlockedByPool = false
        while uploaded < maxChunkUploadsPerTick, pendingCursor < pendingAdds.count,
              uploaded == 0 || uploadedPoints < maxPointUploadsPerTick {
            let chunk = pendingAdds[pendingCursor]
            let depth = tagsBatchesWithHierarchyDepth ? chunk.id.depth : nil
            let batches = chunk.batches.map { Self.toRasterBatch($0, depth: depth) }
            if cloud.freeSlotCount < batches.count {
                // No pool at all: nothing will ever fit, so say why and stop.
                if let failure = cloud.allocationFailure {
                    lastError = "\(failure)"
                    break
                }
                // A chunk wider than the entire pool can never fit — that's a
                // configuration error (the pool is smaller than a single
                // chunk). Drop it permanently, otherwise it wedges the head of
                // the queue forever and starves every chunk behind it.
                if batches.count > cloud.batchCount {
                    lastError = "chunk needs \(batches.count) slots but pool capacity is \(cloud.batchCount); raise maxResidentBatches"
                    pendingCursor += 1
                    pendingIDs.remove(chunk.id)
                    pendingPoints -= chunk.totalPointCount
                    continue
                }
                // The pool is merely full right now. Do NOT consume the chunk:
                // leave it at the cursor so a future tick retries it once an
                // eviction frees a slot, and stop draining this tick — nothing
                // will free a slot until then, so burning the rest of the cap
                // (and re-checking every queued chunk) is pointless. Dropping
                // it here instead would strand the chunk permanently: the
                // source's residency model already counts it on the GPU and
                // won't re-emit it until the scorer evicts and re-admits it,
                // leaving a hole in the cloud while the camera holds still.
                //
                // Slots freed this tick may still be read by a frame in flight
                // and come back within a frame or two; waiting for them is
                // normal and not worth reporting.
                uploadsBlockedByPool = true
                if cloud.freeSlotCount + cloud.reclaimingSlotCount < batches.count {
                    lastError = "slot pool full (capacity \(cloud.batchCount)); raise budget or maxResidentBatches"
                }
                break
            }
            pendingCursor += 1
            pendingIDs.remove(chunk.id)
            pendingPoints -= chunk.totalPointCount
            let slots = cloud.addBatches(
                positionsXYZLow: chunk.xyzLow,
                positionsXYZMed: chunk.xyzMed,
                positionsXYZHigh: chunk.xyzHigh,
                colors: chunk.colors,
                levels: chunk.levels,
                batches: batches,
                commit: false
            )
            slotsByChunk[chunk.id] = slots
            dirty = true
            uploaded += 1
            uploadedPoints += chunk.totalPointCount
        }
        if pendingCursor == pendingAdds.count {
            pendingAdds.removeAll(keepingCapacity: true)
            pendingCursor = 0
        } else if pendingCursor > 64, pendingCursor * 2 > pendingAdds.count {
            pendingAdds.removeFirst(pendingCursor)
            pendingCursor = 0
        }

        if dirty { cloud.commitBatchUpdates() }

        residentChunks = slotsByChunk.count
        residentPoints = cloud.pointCount
    }

    /// Closes the underlying source. Idempotent on the source side.
    public func close() {
        pendingAdds.removeAll()
        pendingIDs.removeAll()
        pendingCursor = 0
        pendingPoints = 0
        source.close()
    }

    private static func toRasterBatch(_ s: StreamingRasterBatch, depth: Int?) -> RasterBatch {
        var b = RasterBatch(
            min: SIMD3<Float>(s.minX, s.minY, s.minZ),
            max: SIMD3<Float>(s.maxX, s.maxY, s.maxZ),
            numPoints: s.numPoints,
            firstPoint: s.firstPoint,
            fileIndex: s.fileIndex
        )
        b.state = s.state
        // Carry the packed cumulative LOD level counts (padding3…6) through.
        // SwiftPDAL stores each batch level-ascending and fills these so the
        // cull kernel can bound its draw to a LOD threshold; dropping them
        // leaves `cum[7] == 0`, the "unbucketed" sentinel, which forces every
        // streamed chunk to a full-range draw and makes lodBias a no-op on
        // streamed data.
        b.padding3 = s.padding3
        b.padding4 = s.padding4
        b.padding5 = s.padding5
        b.padding6 = s.padding6
        // A COPC node only holds the points that refine its ancestors, and the
        // source keeps those ancestors resident (hierarchy residency), so the
        // cull pass may count them towards this batch's density.
        b.additiveLODDepth = depth
        return b
    }
}
