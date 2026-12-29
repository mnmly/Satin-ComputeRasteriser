import CoreGraphics
import Foundation
import ImageIO
import Metal
import Satin
import simd
import Testing
import SwiftPDAL
@testable import SatinComputeRasteriser
@testable import SatinComputeRasteriserStreaming

// MARK: - Env-gated render + streaming benchmark against a real COPC dataset.
//
// Skips unless `SATIN_CR_BENCH_COPC` names one or more readable COPC LAZ files
// (colon-separated; several files stream concurrently as separate clouds
// sharing the budget, the multi-cloud path). Run in Release
// (Debug is dominated by retain/release noise — see CLAUDE.md):
//
//   SATIN_CR_BENCH_COPC=/path/to/file.copc.laz \
//     swift test -c release -Xswiftc -enable-testing --filter largeCloudRenderBench
//
// Optional knobs:
//   SATIN_CR_BENCH_BUDGET_MB   total streaming budget (default 4096)
//   SATIN_CR_BENCH_SIZE        viewport as WxH (default 2560x1440)
//   SATIN_CR_BENCH_SETTLE_S    per-pose settle timeout in seconds (default 90)
//   SATIN_CR_BENCH_PPP         ComputeRasteriserConfiguration.maxPointsPerPixel
//                              (default 0 = unbounded)
//   SATIN_CR_BENCH_EQUAL_SPLIT set to keep several files on an equal budget
//                              split instead of re-splitting by demand
//   SATIN_CR_BENCH_MIN_NODE_PX StreamingOptions.minimumChunkScreenSize, the
//                              residency error bound (default 0 = off)
//   SATIN_CR_BENCH_DECODE_QOS  "medium" or "high" to run the decode workers
//                              at default or user-initiated QoS instead of
//                              utility
//   SATIN_CR_BENCH_DECODE_WORKERS  number of decode workers (default: one per
//                              core, from recommendedOptions)
//   SATIN_CR_BENCH_DUMP_DIR    write one PNG per pose here (for eyeballing
//                              that a change didn't alter the image)
//
// For each scripted camera pose the bench streams until the source reports
// the view settled (or the timeout hits), then renders a burst of frames and
// reports GPU time per frame (command-buffer GPU start→end), CPU encode time,
// and the main-thread cost of the adapter's per-tick upload.

private struct PoseResult {
    let name: String
    let settleSeconds: Double
    /// Seconds until the resident point count last changed — when the stream
    /// had effectively filled, whether or not the source called it settled.
    let fillSeconds: Double
    let settled: Bool
    let visibleBatches: Int
    /// Points the cull pass admitted to the depth/colour passes this frame.
    let drawnPoints: Int
    /// Expected points surviving the per-point LOD dither within `drawnPoints`.
    let keptPoints: Int
    let budgetLimited: Bool
    let residentChunks: Int
    let residentPoints: Int
    let residentSlots: Int
    let demandSlots: Int
    let maxAdapterUpdateMS: Double
    let meanAdapterUpdateMS: Double
    let gpuMedianMS: Double
    let gpuP95MS: Double
    let cpuEncodeMedianMS: Double
}

private func percentile(_ values: [Double], _ p: Double) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    let index = min(sorted.count - 1, max(0, Int((Double(sorted.count) * p).rounded(.down))))
    return sorted[index]
}

/// Sum the cull pass's survivors for `cloud` from its last completed frame:
/// visible batch count, Σ activePoints (what the draw passes iterate), and the
/// expected number that then pass the per-point dither test (what they draw).
private func readCullResult(
    _ cloud: ComputeRasteriserPointCloud, device: MTLDevice, queue: MTLCommandQueue
) -> (batches: Int, points: Int, kept: Double) {
    guard let counter = cloud.cullCounterBuffer,
          let visible = cloud.visibleBatchesBuffer,
          let counterCopy = device.makeBuffer(length: counter.length, options: .storageModeShared),
          let visibleCopy = device.makeBuffer(length: visible.length, options: .storageModeShared),
          let commandBuffer = queue.makeCommandBuffer(),
          let blit = commandBuffer.makeBlitCommandEncoder()
    else { return (0, 0, 0) }
    blit.copy(from: counter, sourceOffset: 0, to: counterCopy, destinationOffset: 0, size: counter.length)
    blit.copy(from: visible, sourceOffset: 0, to: visibleCopy, destinationOffset: 0, size: visible.length)
    blit.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    let count = Int(counterCopy.contents().load(as: UInt32.self))
    let batches = visibleCopy.contents().bindMemory(to: VisibleBatch.self, capacity: count)
    guard let batchesBuffer = cloud.batchesBuffer else { return (count, 0, 0) }
    let source = batchesBuffer.contents().bindMemory(to: RasterBatch.self, capacity: cloud.batchCount)
    var points = 0
    var kept = 0.0
    for index in 0 ..< count {
        let visibleBatch = batches[index]
        points += Int(visibleBatch.activePoints)
        let cumulative = source[Int(visibleBatch.batchIndex)].lodCumulativeCounts
        var below = 0
        for level in 0 ..< 8 {
            let inLevel = Int(cumulative[level]) - below
            below = Int(cumulative[level])
            let fraction = min(max(visibleBatch.lodThreshold - Float(level) + 0.5, 0), 1)
            kept += Double(inLevel) * Double(fraction)
        }
    }
    return (count, points, kept)
}

/// Per-octree-depth breakdown of what the cull pass let through, with a CPU
/// replica of the kernel's projected-footprint estimate, to show where the
/// surviving points sit. Diagnostic only (`SATIN_CR_BENCH_DEPTHS=1`).
private func printDepthBreakdown(
    _ cloud: ComputeRasteriserPointCloud, camera: Camera, width: Int, height: Int,
    device: MTLDevice, queue: MTLCommandQueue
) {
    guard let counter = cloud.cullCounterBuffer,
          let visible = cloud.visibleBatchesBuffer,
          let batchesBuffer = cloud.batchesBuffer,
          let counterCopy = device.makeBuffer(length: counter.length, options: .storageModeShared),
          let visibleCopy = device.makeBuffer(length: visible.length, options: .storageModeShared),
          let commandBuffer = queue.makeCommandBuffer(),
          let blit = commandBuffer.makeBlitCommandEncoder()
    else { return }
    blit.copy(from: counter, sourceOffset: 0, to: counterCopy, destinationOffset: 0, size: counter.length)
    blit.copy(from: visible, sourceOffset: 0, to: visibleCopy, destinationOffset: 0, size: visible.length)
    blit.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    let count = Int(counterCopy.contents().load(as: UInt32.self))
    let visibleBatches = visibleCopy.contents().bindMemory(to: VisibleBatch.self, capacity: count)
    let source = batchesBuffer.contents().bindMemory(to: RasterBatch.self, capacity: cloud.batchCount)

    struct Row { var batches = 0; var points = 0; var kept = 0.0; var area = 0.0; var uncapped = 0 }
    var rows = [Row](repeating: Row(), count: 16)
    let view = camera.viewMatrix
    let projection = camera.projectionMatrix
    let scale0 = SIMD2<Float>(Float(width) * 0.5 * projection[0][0], Float(height) * 0.5 * projection[1][1])
    for index in 0 ..< count {
        let visibleBatch = visibleBatches[index]
        let batch = source[Int(visibleBatch.batchIndex)]
        let depth = min(15, batch.additiveLODDepth ?? 15)
        let cumulative = batch.lodCumulativeCounts
        var below = 0
        var kept = 0.0
        for level in 0 ..< 8 {
            let inLevel = Int(cumulative[level]) - below
            below = Int(cumulative[level])
            kept += Double(inLevel) * Double(min(max(visibleBatch.lodThreshold - Float(level) + 0.5, 0), 1))
        }
        let lo = SIMD3<Float>(batch.minX, batch.minY, batch.minZ)
        let hi = SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ)
        let size = hi - lo
        let ex = SIMD3<Float>(view[0].x, view[0].y, view[0].z) * size.x
        let ey = SIMD3<Float>(view[1].x, view[1].y, view[1].z) * size.y
        let ez = SIMD3<Float>(view[2].x, view[2].y, view[2].z) * size.z
        let center = view * SIMD4<Float>((lo + hi) * 0.5, 1)
        let nearest = -center.z - 0.5 * (abs(ex.z) + abs(ey.z) + abs(ez.z))
        rows[depth].batches += 1
        rows[depth].points += Int(batch.numPoints)
        rows[depth].kept += kept
        if nearest <= 1e-6 {
            rows[depth].uncapped += 1
            continue
        }
        let scale = scale0 / nearest
        let a = SIMD2<Float>(ex.x, ex.y) * scale
        let b = SIMD2<Float>(ey.x, ey.y) * scale
        let c = SIMD2<Float>(ez.x, ez.y) * scale
        let area = abs(a.x * b.y - a.y * b.x) + abs(b.x * c.y - b.y * c.x) + abs(a.x * c.y - a.y * c.x)
        rows[depth].area += Double(min(area, Float(width * height)))
    }
    print("  depth  batches      points        kept  area/screen  pts/px  uncapped   [\(cloud.label)]")
    let screen = Double(width * height)
    for (depth, row) in rows.enumerated() where row.batches > 0 {
        print(String(format: "  %5d %8d %11d %11d %12.2f %7.2f %9d",
                     depth, row.batches, row.points, Int(row.kept), row.area / screen,
                     row.area > 0 ? Double(row.points) / row.area : 0, row.uncapped))
    }
}

private func writePNG(_ texture: MTLTexture, to url: URL, device: MTLDevice, queue: MTLCommandQueue) {
    let bytesPerRow = texture.width * 4
    guard let staging = device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared),
          let commandBuffer = queue.makeCommandBuffer(),
          let blit = commandBuffer.makeBlitCommandEncoder()
    else { return }
    blit.copy(
        from: texture, sourceSlice: 0, sourceLevel: 0,
        sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
        sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
        to: staging, destinationOffset: 0,
        destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * texture.height
    )
    blit.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    let data = Data(bytes: staging.contents(), count: staging.length)
    // Alpha is cloud coverage; drop it so uncovered pixels read as black.
    guard let provider = CGDataProvider(data: data as CFData),
          let image = CGImage(
              width: texture.width, height: texture.height,
              bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: bytesPerRow,
              space: CGColorSpaceCreateDeviceRGB(),
              bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
          ),
          let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)
    else { return }
    CGImageDestinationAddImage(destination, image, nil)
    CGImageDestinationFinalize(destination)
}

private func milliseconds(_ duration: Duration) -> Double {
    let c = duration.components
    return Double(c.seconds) * 1e3 + Double(c.attoseconds) * 1e-15
}

@Test func largeCloudRenderBench() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let paths = env["SATIN_CR_BENCH_COPC"], !paths.isEmpty else {
        print("[SKIP] largeCloudRenderBench: set SATIN_CR_BENCH_COPC to a COPC path to run this bench.")
        return
    }
    let urls = paths.split(separator: ":").map { URL(fileURLWithPath: String($0)) }
    for url in urls where !FileManager.default.fileExists(atPath: url.path) {
        Issue.record("SATIN_CR_BENCH_COPC points to a missing file: \(url.path)")
        return
    }
    let budgetMB = env["SATIN_CR_BENCH_BUDGET_MB"].flatMap(Int.init) ?? 4096
    let settleTimeout = env["SATIN_CR_BENCH_SETTLE_S"].flatMap(Double.init) ?? 90
    var width = 2560
    var height = 1440
    if let size = env["SATIN_CR_BENCH_SIZE"]?.split(separator: "x").compactMap({ Int($0) }), size.count == 2 {
        width = size[0]
        height = size[1]
    }

    let dumpDirectory = env["SATIN_CR_BENCH_DUMP_DIR"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    if let dumpDirectory {
        try FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
    }

    let device = try #require(MTLCreateSystemDefaultDevice(), "bench requires a Metal device")
    let context = Context(device: device, sampleCount: 1, colorPixelFormat: .rgba8Unorm)
    let queue = try #require(device.makeCommandQueue())

    let openClock = ContinuousClock.now
    let minimumNodePixels = env["SATIN_CR_BENCH_MIN_NODE_PX"].flatMap(Float.init) ?? 0
    var streams: [StreamedPointCloud] = []
    for url in urls {
        var options = StreamedPointCloud.recommendedOptions(minimumChunkScreenSize: minimumNodePixels)
        if let workers = env["SATIN_CR_BENCH_DECODE_WORKERS"].flatMap(Int.init), workers > 0 {
            options.maxInFlightLoads = options.maxInFlightLoads / options.decodeConcurrency * workers
            options.decodeConcurrency = workers
        }
        let source = try await CopcStreamingPointCloudSource.open(url, options: options)
        streams.append(StreamedPointCloud(
            source: source,
            context: context,
            budgetBytes: budgetMB * 1024 * 1024 / urls.count,
            capacityBytes: budgetMB * 1024 * 1024,
            maxSlots: StreamedPointCloud.defaultMaxSlots / urls.count,
            label: url.deletingPathExtension().lastPathComponent
        ))
    }
    // Decode workers default to utility QoS, which keeps them off the fastest
    // cores so they never compete with a live render loop.
    let decodePriority: TaskPriority? = switch env["SATIN_CR_BENCH_DECODE_QOS"] {
    case "high": .userInitiated
    case "medium": .medium
    default: nil
    }
    if let decodePriority {
        for stream in streams { stream.source.setDecodeWorkerPriority(decodePriority) }
    }
    let openMS = milliseconds(ContinuousClock.now - openClock)
    // Same sharing the example app does: an equal split to start, then
    // re-split by on-screen demand about once a second.
    let info = streams[0].source.info
    let totalSlots = max(1, budgetMB * 1024 * 1024 / (info.pointsPerBatch * info.bytesPerPoint))
    let splitByDemand = urls.count > 1 && env["SATIN_CR_BENCH_EQUAL_SPLIT"] == nil

    let rasteriser = ComputeRasteriser(context: context, label: "Bench")
    // The example app's defaults.
    rasteriser.configuration = ComputeRasteriserConfiguration(
        pointSizeMode: .screenSpace,
        minimumPointSize: 1.0,
        maximumPointSize: 5.0,
        pointSizeScale: 5.0,
        maxPointsPerPixel: env["SATIN_CR_BENCH_PPP"].flatMap(Float.init) ?? 0
    )
    for stream in streams { _ = rasteriser.addPointCloud(stream.cloud) }
    rasteriser.resize(size: (Float(width), Float(height)))
    let viewport = SIMD4<Float>(0, 0, Float(width), Float(height))
    let viewportSize = SIMD2<Float>(Float(width), Float(height))

    // Poses frame the first dataset. Every source is pre-shifted to its own
    // near-origin space, so the others overlap it — a worst case for overdraw.
    let (bmin, bmax) = streams[0].shiftedBounds
    let center = (bmin + bmax) * 0.5
    let radius = max(simd_length(bmax - bmin) * 0.5, 0.01)

    let camera = PerspectiveCamera(context: context, label: "bench",
                                   position: .zero, near: 0.01, far: 1000, fov: 45)
    camera.aspect = Float(width) / Float(height)

    func place(position: SIMD3<Float>, target: SIMD3<Float>) {
        let d = max(simd_length(position - target), 0.01)
        camera.near = max(d - radius * 3, radius * 0.0005)
        camera.far = d + radius * 4
        camera.position = position
        camera.lookAt(target: target)
    }

    /// Render one frame; returns (gpu ms, cpu encode ms).
    func renderFrame() -> (Double, Double) {
        guard let commandBuffer = queue.makeCommandBuffer() else { return (0, 0) }
        let start = ContinuousClock.now
        rasteriser.update(renderContext: context, camera: camera, viewport: viewport, index: 0)
        rasteriser.encode(commandBuffer)
        let cpu = milliseconds(ContinuousClock.now - start)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return ((commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1e3, cpu)
    }

    func runPose(_ name: String, position: SIMD3<Float>, target: SIMD3<Float>) async -> PoseResult {
        place(position: position, target: target)
        var updateTimes: [Double] = []
        let start = ContinuousClock.now
        var settled = false
        var stableTicks = 0
        var lastResidentPoints = -1
        var fillSeconds = 0.0
        var ticks = 0
        while milliseconds(ContinuousClock.now - start) < settleTimeout * 1e3 {
            ticks += 1
            if splitByDemand, ticks % 30 == 0 {
                StreamedPointCloud.distributeBudget(across: streams, totalSlots: totalSlots)
            }
            let tickStart = ContinuousClock.now
            for stream in streams { stream.update(camera: camera, viewport: viewportSize) }
            updateTimes.append(milliseconds(ContinuousClock.now - tickStart))
            _ = renderFrame()
            let residentNow = streams.reduce(0) { $0 + $1.adapter.residentPoints }
            let residencyChanged = residentNow != lastResidentPoints
            if residencyChanged {
                lastResidentPoints = residentNow
                fillSeconds = milliseconds(ContinuousClock.now - start) / 1e3
            }
            // "Settled" only says everything wanted has arrived; chunks the
            // new view no longer wants leave a few driver ticks later. Wait
            // until residency has also stopped moving for about a second, so
            // the timed frames draw this pose's set and not the last one's.
            if !residencyChanged,
               streams.allSatisfy({ $0.source.isResidencySettled && $0.adapter.pendingUploadCount == 0 }) {
                stableTicks += 1
                if stableTicks >= 60 { settled = true; break }
            } else {
                stableTicks = 0
            }
            try? await Task.sleep(for: .milliseconds(8))
        }
        let settleSeconds = milliseconds(ContinuousClock.now - start) / 1e3
        if !settled {
            for stream in streams {
                let snapshot = await (stream.source as? CopcStreamingPointCloudSource)?._debugSnapshot()
                print("  unsettled[\(stream.cloud.label)]: sourceSettled=\(stream.source.isResidencySettled) pending=\(stream.adapter.pendingUploadCount) free=\(stream.cloud.freeSlotCount) budget=\(stream.budgetSlots) lastError=\(stream.adapter.lastError ?? "-") wanted=\(snapshot?.wanted ?? -1) resident=\(snapshot?.resident ?? -1) inFlight=\(snapshot?.inFlight ?? -1) adapterChunks=\(stream.adapter.residentChunks)")
            }
        }

        var gpu: [Double] = []
        var cpu: [Double] = []
        for _ in 0 ..< 8 { _ = renderFrame() }
        for _ in 0 ..< 90 {
            let (g, c) = renderFrame()
            gpu.append(g)
            cpu.append(c)
        }
        var visibleBatches = 0
        var drawnPoints = 0
        var keptPoints = 0.0
        for stream in streams {
            let cull = readCullResult(stream.cloud, device: device, queue: queue)
            visibleBatches += cull.batches
            drawnPoints += cull.points
            keptPoints += cull.kept
        }
        if env["SATIN_CR_BENCH_DEPTHS"] != nil {
            print("-- \(name)")
            for stream in streams {
                printDepthBreakdown(stream.cloud, camera: camera, width: width, height: height, device: device, queue: queue)
            }
        }
        if let dumpDirectory, let texture = rasteriser.outputTexture {
            writePNG(texture, to: dumpDirectory.appendingPathComponent("\(name).png"), device: device, queue: queue)
        }
        return PoseResult(
            name: name,
            settleSeconds: settleSeconds,
            fillSeconds: fillSeconds,
            settled: settled,
            visibleBatches: visibleBatches,
            drawnPoints: drawnPoints,
            keptPoints: Int(keptPoints),
            budgetLimited: streams.contains { $0.source.residencyBudgetLimited },
            residentChunks: streams.reduce(0) { $0 + $1.adapter.residentChunks },
            residentPoints: streams.reduce(0) { $0 + $1.adapter.residentPoints },
            residentSlots: streams.reduce(0) { $0 + $1.cloud.residentBatchCount },
            demandSlots: streams.reduce(0) { $0 + $1.source.residencyDemandSlots },
            maxAdapterUpdateMS: updateTimes.max() ?? 0,
            meanAdapterUpdateMS: updateTimes.isEmpty ? 0 : updateTimes.reduce(0, +) / Double(updateTimes.count),
            gpuMedianMS: percentile(gpu, 0.5),
            gpuP95MS: percentile(gpu, 0.95),
            cpuEncodeMedianMS: percentile(cpu, 0.5)
        )
    }

    // Pipelines compile lazily on first use; absorb that before timing.
    place(position: center + SIMD3<Float>(0, 0, radius * 4), target: center)
    for _ in 0 ..< 4 { _ = renderFrame() }

    let fov = camera.fov * 0.5 * .pi / 180
    let farDistance = radius / max(tanf(fov), 0.001) * 1.35
    var results: [PoseResult] = []
    // Whole-bounds framing — the pose the example app opens on.
    results.append(await runPose("far", position: center + SIMD3<Float>(0, 0, farDistance), target: center))
    // Oblique three-quarter view at roughly one radius.
    results.append(await runPose(
        "oblique",
        position: center + simd_normalize(SIMD3<Float>(1, -1, 0.7)) * radius * 1.1,
        target: center
    ))
    // Mid zoom toward the centre.
    results.append(await runPose("mid", position: center + SIMD3<Float>(0, 0, farDistance * 0.25), target: center))
    // Close-up inside the cloud, looking across it.
    results.append(await runPose(
        "near",
        position: center + SIMD3<Float>(0, -radius * 0.04, radius * 0.02),
        target: center + SIMD3<Float>(0, radius * 0.1, 0)
    ))
    // Back out: exercises eviction + re-admission of the coarse shell.
    results.append(await runPose("far-again", position: center + SIMD3<Float>(0, 0, farDistance), target: center))

    let stats = streams.map { $0.source.decodeStats() }
    for stream in streams { stream.close() }

    print("=== Large-cloud render bench ===")
    for (url, stream) in zip(urls, streams) {
        let info = stream.source.info
        print("file: \(url.lastPathComponent)  totalPoints=\(info.totalPoints)  maxDepth=\(info.maxDepth)  pool=\(stream.cloud.batchCount) slots x \(stream.cloud.capacity.pointsPerBatch) pts  finalBudget=\(stream.budgetSlots) slots  resident=\(stream.adapter.residentPoints) pts")
    }
    print("maxPointsPerPixel: \(rasteriser.configuration.maxPointsPerPixel)  minimumChunkScreenSize: \(minimumNodePixels)")
    print("viewport: \(width)x\(height)  budget=\(budgetMB) MB total  open=\(String(format: "%.0f", openMS)) ms")
    print("decoded total: chunks=\(stats.reduce(0) { $0 + $1.decodedChunks }) points=\(stats.reduce(0) { $0 + $1.decodedPoints })")
    print("pose       settle(s) fill(s) ok lim  chunks    resident   slots  demand vis-batch    iterated        kept upd-max upd-mean gpu-med gpu-p95 cpu-enc")
    for r in results {
        let stream = String(
            format: "%@ %8.2f %7.2f  %@   %@ %7d %11d %7d %7d",
            r.name.padding(toLength: 10, withPad: " ", startingAt: 0) as NSString,
            r.settleSeconds, r.fillSeconds,
            (r.settled ? "Y" : "n") as NSString, (r.budgetLimited ? "Y" : "-") as NSString,
            r.residentChunks, r.residentPoints, r.residentSlots, r.demandSlots
        )
        let render = String(
            format: " %9d %11d %11d %7.2f %8.3f %7.2f %7.2f %7.3f",
            r.visibleBatches, r.drawnPoints, r.keptPoints,
            r.maxAdapterUpdateMS, r.meanAdapterUpdateMS,
            r.gpuMedianMS, r.gpuP95MS, r.cpuEncodeMedianMS
        )
        print(stream + render)
    }

    #expect(results.allSatisfy { $0.residentPoints > 0 }, "a pose rendered with nothing resident")
}
