import Foundation
import Satin
import SatinComputeRasteriser
import SwiftPDAL
import simd

/// One streamed COPC dataset, wired end to end: the SwiftPDAL source, the
/// renderer-side slot pool sized for it, and the ``StreamingAdapter`` that
/// moves chunks between the two.
///
/// Hosts otherwise have to repeat the pool-sizing arithmetic (bytes per point,
/// slot rounding, dispatch-width ceiling) at every call site, and getting it
/// wrong shows up as "slot pool full" stalls or oversubscribed VRAM. Open a
/// source with ``recommendedOptions(residencyPolicy:minimumChunkScreenSize:)``, build one of these
/// from it, add ``cloud`` to a `ComputeRasteriser`, and call
/// ``update(camera:viewport:)`` once per frame.
public final class StreamedPointCloud {
    /// The SwiftPDAL driver scoring residency and decoding chunks.
    public let source: any StreamingPointCloudSource
    /// The renderer-side slot pool; add this to a `ComputeRasteriser`.
    public let cloud: ComputeRasteriserPointCloud
    /// Routes the source's residency deltas into ``cloud``.
    public let adapter: StreamingAdapter

    /// Upper bound on a single cloud's slot pool. The cull kernel launches one
    /// thread per slot every frame whether or not it is resident, so this
    /// bounds that fixed per-frame cost.
    public static let defaultMaxSlots = 65536

    /// Streaming options tuned for interactive viewing on the current machine:
    /// one decode worker per active core and a per-frame driver tick.
    /// - Parameters:
    ///   - residencyPolicy: How the camera view becomes a wanted set.
    ///   - minimumChunkScreenSize: Residency error bound in pixels: a node
    ///     projecting smaller than this is not loaded, whatever the budget
    ///     allows. `0` (the default) loads everything the budget holds — the
    ///     full-fidelity behaviour. Around 32 leaves close and mid views
    ///     untouched while a wide view of a large file streams in several
    ///     times faster and draws far fewer points, at the price of slightly
    ///     less sub-pixel averaging there; higher values are visibly grainier.
    ///     Change it later with ``setMinimumChunkScreenSize(_:)``.
    public static func recommendedOptions(
        residencyPolicy: ResidencyPolicy = .frustumFirstThenHalo,
        minimumChunkScreenSize: Float = 0
    ) -> StreamingOptions {
        // LAZ decompression is single-threaded per chunk, so going past the
        // core count doesn't help.
        let cores = max(2, ProcessInfo.processInfo.activeProcessorCount)
        return StreamingOptions(
            maxInFlightLoads: cores * 16,
            decodeConcurrency: cores,
            driverTickInterval: .milliseconds(16),
            residencyPolicy: residencyPolicy,
            minimumChunkScreenSize: minimumChunkScreenSize
        )
    }

    /// Size a slot pool for `source` and connect the two.
    ///
    /// The budget is handed to the source in whole slots, the unit the pool
    /// is built from, so what the source *wants* always fits. The pool is
    /// still made ``poolHeadroom`` larger than the largest budget: when the
    /// view changes, chunks on their way out stay resident for a few driver
    /// ticks while their replacements are already arriving, and without room
    /// for that overlap the newcomers queue behind a full pool.
    ///
    /// The source pre-shifts every chunk by `info.originShift` so positions are
    /// small, FP32-safe values near the origin. The cloud deliberately renders
    /// in that shifted space: baking the shift back into the file transform
    /// would put two huge translations into `view * world` and cost several
    /// decimal digits of precision on georeferenced data.
    ///
    /// - Parameters:
    ///   - source: An opened streaming source.
    ///   - context: Satin context providing the Metal device.
    ///   - budgetBytes: Initial resident payload budget for this cloud.
    ///   - capacityBytes: Size of the slot pool, i.e. the most the budget can
    ///     later be raised to; defaults to `budgetBytes`. The pool's buffers
    ///     are allocated up front and cannot grow while streaming.
    ///   - maxSlots: Ceiling on the slot pool; divide
    ///     ``defaultMaxSlots`` across clouds when opening several.
    ///   - label: Label for the cloud and its Metal buffers.
    ///   - decodePriority: Priority of the source's decode workers; see
    ///     ``setDecodePriority(_:)``.
    public init(
        source: any StreamingPointCloudSource,
        context: Context,
        budgetBytes: Int,
        capacityBytes: Int? = nil,
        maxSlots: Int = StreamedPointCloud.defaultMaxSlots,
        label: String = "ComputeRasteriserPointCloud.Streaming",
        decodePriority: TaskPriority = .userInitiated
    ) {
        self.source = source
        source.setDecodeWorkerPriority(decodePriority)
        let largestBudget = Self.slots(forBytes: max(budgetBytes, capacityBytes ?? budgetBytes), source: source)
        let poolSlots = min(Int((Double(largestBudget) * Self.poolHeadroom).rounded(.up)), max(1, maxSlots))
        maxBudgetSlots = max(1, Int(Double(poolSlots) / Self.poolHeadroom))
        let capacity = ComputeRasteriserCapacity(
            maxResidentBatches: poolSlots,
            pointsPerBatch: source.info.pointsPerBatch
        )
        cloud = ComputeRasteriserPointCloud(context: context, capacity: capacity, label: label)
        adapter = StreamingAdapter(source: source, cloud: cloud)
        setBudget(bytes: budgetBytes)
    }

    /// Bounds of the dataset in the shifted space ``cloud`` renders in.
    public var shiftedBounds: (min: SIMD3<Float>, max: SIMD3<Float>) {
        let shift = SIMD3<Float>(source.info.originShift)
        return (source.info.bounds.min - shift, source.info.bounds.max - shift)
    }

    /// How much larger than the budget the slot pool is made.
    public static let poolHeadroom = 1.25

    /// The largest budget this cloud's pool can serve.
    public let maxBudgetSlots: Int

    /// Slots the source may currently fill; at most ``maxBudgetSlots``.
    public private(set) var budgetSlots: Int = 0

    /// Change the resident payload budget on the live source. Clamped to
    /// ``maxBudgetSlots``.
    /// - Parameter bytes: New budget for this cloud.
    public func setBudget(bytes: Int) {
        setBudget(slots: Self.slots(forBytes: bytes, source: source))
    }

    /// Change the budget in whole slots. Clamped to ``maxBudgetSlots``.
    /// - Parameter slots: New budget for this cloud.
    public func setBudget(slots: Int) {
        let clamped = min(max(1, slots), maxBudgetSlots)
        guard clamped != budgetSlots else { return }
        budgetSlots = clamped
        source.setBudget(slots: clamped)
    }

    /// Change the residency error bound on the live source; `0` removes it.
    /// See ``recommendedOptions(residencyPolicy:minimumChunkScreenSize:)``.
    /// - Parameter pixels: Smallest on-screen node size still worth loading.
    public func setMinimumChunkScreenSize(_ pixels: Float) {
        source.setMinimumChunkScreenSize(pixels)
    }

    /// Change the priority of the live source's decode workers.
    ///
    /// SwiftPDAL starts them at `.utility`, which keeps them off the fastest
    /// cores; a view then takes about twice as long to stream in. This type
    /// defaults to `.userInitiated` because the adapter bounds its per-frame
    /// work whatever the decode rate. Pass `.utility` if decoding visibly
    /// competes with the render loop, e.g. on a machine with few cores.
    /// - Parameter priority: New priority for the decode workers.
    public func setDecodePriority(_ priority: TaskPriority) {
        source.setDecodeWorkerPriority(priority)
    }

    /// Split a total slot budget across several clouds in proportion to how
    /// much each one's current view is asking for.
    ///
    /// An equal split starves the cloud filling the screen while a small or
    /// off-screen neighbour sits on budget it cannot use. Each cloud first
    /// gets a floor (so one that comes into view has coarse coverage to show
    /// straight away), and the rest follows
    /// `StreamingPointCloudSource.residencyDemandSlots`; before any source has
    /// scored a view, demand is zero everywhere and the split is equal.
    /// Call it every so often (once a second is plenty) — demand only moves
    /// with the camera.
    ///
    /// - Parameters:
    ///   - clouds: The clouds sharing the budget.
    ///   - totalSlots: Slots to distribute across all of them.
    ///   - floorFraction: Share of an equal split every cloud is guaranteed.
    public static func distributeBudget(
        across clouds: [StreamedPointCloud],
        totalSlots: Int,
        floorFraction: Double = 0.1
    ) {
        let shares = budgetShares(
            demands: clouds.map { $0.source.residencyDemandSlots },
            capacities: clouds.map(\.maxBudgetSlots),
            totalSlots: totalSlots,
            floorFraction: floorFraction
        )
        for (cloud, share) in zip(clouds, shares) { cloud.setBudget(slots: share) }
    }

    /// The arithmetic behind ``distributeBudget(across:totalSlots:floorFraction:)``.
    static func budgetShares(
        demands: [Int],
        capacities: [Int],
        totalSlots: Int,
        floorFraction: Double
    ) -> [Int] {
        let count = demands.count
        guard count > 0 else { return [] }
        let equal = max(1, totalSlots / count)
        let floor = max(1, Int(Double(equal) * min(max(floorFraction, 0), 1)))
        var shares = capacities.map { min(floor, $0) }
        var remaining = max(0, totalSlots - shares.reduce(0, +))
        // Hand out the rest by demand; whatever a cloud can't take (it hit its
        // demand or its pool) goes back round to the others.
        var open = Array(0 ..< count)
        let totalDemand = demands.reduce(0, +)
        while remaining > 0, !open.isEmpty {
            let weights = open.map { totalDemand > 0 ? Double(demands[$0]) : 1.0 }
            let weightSum = weights.reduce(0, +)
            guard weightSum > 0 else { break }
            var handedOut = 0
            var stillOpen: [Int] = []
            for (index, weight) in zip(open, weights) {
                // A cloud never needs more than it asks for or can hold.
                let limit = totalDemand > 0 ? min(capacities[index], max(floor, demands[index])) : capacities[index]
                let offer = Int(Double(remaining) * weight / weightSum)
                let taken = min(offer, max(0, limit - shares[index]))
                shares[index] += taken
                handedOut += taken
                if shares[index] < limit, taken > 0 { stillOpen.append(index) }
            }
            if handedOut == 0 { break }
            remaining -= handedOut
            open = stillOpen
        }
        return shares
    }

    /// Per-frame tick; see ``StreamingAdapter/update(camera:viewport:)``.
    /// - Parameters:
    ///   - camera: Active scene camera.
    ///   - viewport: Render target size in pixels.
    public func update(camera: Camera, viewport: SIMD2<Float>) {
        adapter.update(camera: camera, viewport: viewport)
    }

    /// Stop the source and drop queued uploads. The cloud stays valid (and
    /// keeps drawing whatever is resident) until removed from the rasteriser.
    public func close() {
        adapter.close()
    }

    private static func slots(forBytes bytes: Int, source: any StreamingPointCloudSource) -> Int {
        let bytesPerSlot = source.info.pointsPerBatch * source.info.bytesPerPoint
        return max(1, bytes / max(1, bytesPerSlot))
    }
}
