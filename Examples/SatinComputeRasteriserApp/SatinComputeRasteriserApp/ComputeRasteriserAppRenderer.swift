import Metal
import Observation
import Satin
import SatinComputeRasteriser
import simd
#if canImport(SwiftPDAL)
import SwiftPDAL
import SatinComputeRasteriserStreaming
#endif

/// Mirror of SwiftPDAL.ResidencyPolicy that doesn't require importing
/// SwiftPDAL into the AppState (which must compile without the dep).
public enum StreamingResidencyChoice: String, CaseIterable, Hashable {
    /// SwiftPDAL's `frustumFirstThenHalo` — frustum-visible chunks first,
    /// then surround the camera with leftover budget.
    case halo
    /// SwiftPDAL's `distanceOnly` — no frustum gate, fill nearest-first.
    /// Matches the "load it all" feel of non-streaming renderers.
    case distance
}

@Observable
public final class ComputeRasteriserAppState {
    public var status: String = "Fixture"
    public var errorMessage: String?
    public var mode: ComputeRasteriserMode = .highQualityAverage
    public var pointSizeMode: PointSizeMode = .screenSpace
    public var minimumPointSize: Float = 1.0
    public var maximumPointSize: Float = 5.0
    public var pointSizeScale: Float = 5.0
    public var lodBias: Int = 0
    public var enableFrustumCulling: Bool = true
    public var colorizeChunks: Bool = false
    public var holeFillIterations: Int = 0
    public var enableCLOD: Bool = true
    public var enableLODDither: Bool = true
    /// `ComputeRasteriserConfiguration.maxPointsPerPixel`; 0 = uncapped (the
    /// full-fidelity default). Raising it trades averaging quality for speed.
    public var maxPointsPerPixel: Float = 0
    /// Streaming-mode telemetry. Updated from the streamed clouds each frame.
    /// Zero in non-streaming (PLY/fixture) mode.
    public var streamingChunks: Int = 0
    public var streamingPoints: Int = 0
    /// Whether every stream has everything its budget allows for the current
    /// view resident.
    public var streamingSettled: Bool = false
    /// Total streaming budget in MB, shared by every open cloud.
    public var streamingBudgetMB: Int = 1024
    public var isStreaming: Bool = false
    public var streamingResidency: StreamingResidencyChoice = .halo
    /// Residency error bound in pixels (`StreamingOptions.minimumChunkScreenSize`);
    /// 0 = off, the full-fidelity default.
    public var streamingDetailBound: Float = 0
    /// Run the decode workers at user-initiated priority instead of utility.
    /// Views stream in much faster, but decoding then competes with the
    /// render loop for the fastest cores; off by default.
    public var streamingFastDecode: Bool = false

    // Depth of field (weighted-blended-OIT translucent defocus + jitter spread).
    // The focus band is a FRACTION of the focal distance, so it auto-scales to
    // whatever cloud is loaded. See ComputeRasteriserConfiguration.tintAlphaIsCoverage.
    public var dofEnabled: Bool = false
    public var dofTranslucent: Bool = true   // see-through defocus (OIT)
    public var dofJitter: Bool = true         // scatter spread (displacement)
    public var dofAutoFocus: Bool = true      // focus on the cloud centre
    public var dofFocus: Float = 1.0          // manual focal distance (world units)
    public var dofBand: Float = 0.04          // sharp half-band (fraction of focal dist)
    public var dofFalloff: Float = 0.25       // ramp to full effect (fraction)
    public var dofScatter: Float = 0.05       // jitter spread (fraction)
    public var dofMaxDefocus: Float = 0.85    // transparency cap (1 = can vanish)
    public var dofFocusMax: Float = 10        // manual-focus slider upper bound

    public init() {}
}

#if canImport(SwiftPDAL)
private extension StreamingResidencyChoice {
    var policy: SwiftPDAL.ResidencyPolicy {
        self == .distance ? .distanceOnly : .frustumFirstThenHalo
    }
}
#endif

open class ComputeRasteriserAppRenderer: ViewRenderer, @unchecked Sendable {
    public lazy var renderer = RenderEncoder(context: defaultContext)
    public lazy var rasteriser = ComputeRasteriser(context: defaultContext)
    public private(set) lazy var pointCloud = ComputeRasteriserPointCloud(
        context: defaultContext,
        packed: PackedPointCloudFixtures.cubeGrid(pointsPerAxis: 28)
    )
    public lazy var scene = Object(context: defaultContext, label: "Compute Rasteriser App", [rasteriser])

    private var currentViewport: SIMD2<Float> = SIMD2(800, 600)

    #if canImport(SwiftPDAL)
    // One streamed cloud per open COPC file. The rasteriser traverses and
    // merges all clouds per frame, so concurrent streams "just work" — this
    // exercises the merged multi-cloud dispatch path.
    private var streams: [StreamedPointCloud] = []
    private var lastCOPCURLs: [URL] = []
    private var framesSinceBudgetSplit = 0
    /// Demand only moves with the camera, so re-splitting the budget about
    /// once a second is plenty.
    private static let budgetSplitInterval = 60
    #endif
    public lazy var camera = PerspectiveCamera(
        context: defaultContext,
        position: [0.0, 0.0, 2.4],
        near: 0.01,
        far: 100.0,
        fov: 45.0
    )
    public private(set) var cameraController: PerspectiveCameraController?
    public let appState: ComputeRasteriserAppState
    private let initialPLYURL: URL?
    /// COPC files to auto-load on `setup()` (from repeatable `--copc <path>`
    /// launch arguments). Loaded through the same path as the file importer.
    private let initialCOPCURLs: [URL]

    // Depth-of-field passes (created in setup from embedded kernels).
    private var displacementPass: DisplacementPass?
    private var tintPass: TintPass?
    private var cloudCenter: SIMD3<Float> = .zero

    // Byte-compatible with the embedded .metal `CameraUniforms` / `DofParams`.
    private struct DofCameraUniforms {
        var modelView: simd_float4x4 = matrix_identity_float4x4
        var near: Float = 0.01
        var far: Float = 100
        var focalDistance: Float = 1
    }
    private struct DofParams {
        var band: Float = 0.04
        var falloff: Float = 0.25
        var scatter: Float = 0.05
        var maxDefocus: Float = 0.85
    }

    public init(
        initialPLYURL: URL? = nil,
        initialCOPCURLs: [URL] = [],
        initialMode: ComputeRasteriserMode = .highQualityAverage,
        appState: ComputeRasteriserAppState = ComputeRasteriserAppState()
    ) {
        self.initialPLYURL = initialPLYURL
        self.initialCOPCURLs = initialCOPCURLs
        self.appState = appState
        self.appState.mode = initialMode
        let device = MTLCreateSystemDefaultDevice()!
        let context = Context(
            device: device,
            sampleCount: 1,
            colorPixelFormat: .bgra8Unorm,
            depthPixelFormat: .depth32Float
        )
        super.init(context: context)
    }

    open override func setup() {
        renderer.setClearColor([0.025, 0.028, 0.034, 1.0])
        rasteriser.addPointCloud(pointCloud)
        rasteriser.configuration.backgroundColor = [0, 0, 0, 0]
        rasteriser.configuration.mode = appState.mode
        rasteriser.configuration.pointSizeMode = appState.pointSizeMode
        rasteriser.configuration.minimumPointSize = appState.minimumPointSize
        rasteriser.configuration.maximumPointSize = appState.maximumPointSize
        rasteriser.configuration.pointSizeScale = appState.pointSizeScale
        rasteriser.configuration.lodBias = appState.lodBias
        rasteriser.configuration.enableFrustumCulling = appState.enableFrustumCulling
        rasteriser.configuration.colorizeChunks = appState.colorizeChunks
        rasteriser.configuration.holeFillIterations = appState.holeFillIterations
        rasteriser.configuration.enableCLOD = appState.enableCLOD
        rasteriser.configuration.enableLODDither = appState.enableLODDither
        rasteriser.configuration.maxPointsPerPixel = appState.maxPointsPerPixel
        camera.lookAt(target: .zero)
        cameraController = PerspectiveCameraController(camera: camera, view: metalView)
        cameraController?.defaultDistance = 2.4
        cameraController?.enable()

        makeDofPasses()

        if let initialPLYURL {
            loadPLY(url: initialPLYURL)
        }
        #if canImport(SwiftPDAL)
        if !initialCOPCURLs.isEmpty {
            loadCOPC(urls: initialCOPCURLs)
        }
        #endif
    }

    open override func update() {
        cameraController?.update()
        #if canImport(SwiftPDAL)
        if !streams.isEmpty {
            framesSinceBudgetSplit += 1
            if streams.count > 1, framesSinceBudgetSplit >= Self.budgetSplitInterval {
                framesSinceBudgetSplit = 0
                StreamedPointCloud.distributeBudget(across: streams, totalSlots: totalBudgetSlots)
            }
            var chunks = 0
            var points = 0
            var settled = true
            var firstError: String?
            for stream in streams {
                stream.update(camera: camera, viewport: currentViewport)
                chunks += stream.adapter.residentChunks
                points += stream.adapter.residentPoints
                settled = settled && stream.source.isResidencySettled
                if firstError == nil { firstError = stream.adapter.lastError }
            }
            DispatchQueue.main.async { [appState, chunks, points, settled, firstError] in
                // Observation notifies on every write, so skip the ones that
                // wouldn't change anything.
                if appState.streamingChunks != chunks { appState.streamingChunks = chunks }
                if appState.streamingPoints != points { appState.streamingPoints = points }
                if appState.streamingSettled != settled { appState.streamingSettled = settled }
                if let firstError, appState.errorMessage != firstError { appState.errorMessage = firstError }
            }
        }
        #endif
    }

    open override func cleanup() {
        cameraController?.disable()
        cameraController = nil
        super.cleanup()
    }

    open override func draw(renderPassDescriptor: MTLRenderPassDescriptor, commandBuffer: MTLCommandBuffer) {
        encodeDof(commandBuffer: commandBuffer)
        renderer.draw(
            renderPassDescriptor: renderPassDescriptor,
            commandBuffer: commandBuffer,
            scene: scene,
            camera: camera
        )
        rasteriser.draw(renderPassDescriptor: renderPassDescriptor, commandBuffer: commandBuffer)
    }

    open override func resize(size: (width: Float, height: Float), scaleFactor: Float) {
        camera.aspect = size.width / size.height
        cameraController?.resize(size)
        renderer.resize(size)
        rasteriser.resize(size: size, scaleFactor: scaleFactor)
        currentViewport = SIMD2(size.width, size.height)
    }

    public func loadPLY(url: URL) {
        do {
            let shouldStop = url.startAccessingSecurityScopedResource()
            defer {
                if shouldStop {
                    url.stopAccessingSecurityScopedResource()
                }
            }

            let packed = try PLYPointCloudLoader.load(url: url)
            pointCloud.replacePackedPointCloud(packed)
            frameCamera(to: packed)
            DispatchQueue.main.async { [appState] in
                appState.status = url.lastPathComponent
                appState.errorMessage = nil
            }
        } catch {
            DispatchQueue.main.async { [appState] in
                appState.errorMessage = error.localizedDescription
            }
        }
    }

    #if canImport(SwiftPDAL)
    /// Convenience single-file entry point — loads `url` as a one-element set.
    public func loadCOPC(url: URL) {
        loadCOPC(urls: [url])
    }

    /// Open one or more COPC LAZ files, each as its own streamed cloud, all
    /// added to the scene. Replaces whatever set is currently loaded (the
    /// previous streams and the PLY/fixture cloud are torn down first). The
    /// `streamingBudgetMB` total is shared by the N sources — equally at
    /// first, then by on-screen demand — and the camera frames to the first
    /// source's bounds.
    public func loadCOPC(urls: [URL]) {
        guard !urls.isEmpty else { return }
        Task.detached { [weak self] in
            guard let self else { return }
            // Tear down the existing set on the main actor before any source
            // opens, so installs only ever append.
            let (totalBytes, residency, detailBound) = await MainActor.run { () -> (Int, StreamingResidencyChoice, Float) in
                self.lastCOPCURLs = urls
                self.teardownStreamingSet()
                self.appState.status = urls.count == 1
                    ? urls[0].lastPathComponent
                    : "\(urls[0].lastPathComponent) +\(urls.count - 1)"
                self.appState.errorMessage = nil
                self.appState.isStreaming = true
                self.appState.streamingChunks = 0
                self.appState.streamingPoints = 0
                self.appState.streamingSettled = false
                return (self.totalBudgetBytes, self.appState.streamingResidency, self.appState.streamingDetailBound)
            }
            await withTaskGroup(of: Void.self) { group in
                for url in urls {
                    group.addTask {
                        await self.openAndInstall(
                            url: url, totalBudgetBytes: totalBytes,
                            residency: residency, detailBound: detailBound, cloudCount: urls.count
                        )
                    }
                }
            }
        }
    }

    private func openAndInstall(url: URL, totalBudgetBytes: Int, residency: StreamingResidencyChoice, detailBound: Float, cloudCount: Int) async {
        let shouldStop = url.startAccessingSecurityScopedResource()
        defer {
            if shouldStop { url.stopAccessingSecurityScopedResource() }
        }
        do {
            let source = try await SwiftPDAL.CopcStreamingPointCloudSource.open(
                url, options: StreamedPointCloud.recommendedOptions(
                    residencyPolicy: residency.policy, minimumChunkScreenSize: detailBound
                )
            )
            await MainActor.run {
                self.installStreamingSource(source, url: url, totalBudgetBytes: totalBudgetBytes, cloudCount: cloudCount)
            }
        } catch {
            // Also log to stdout — the HUD isn't visible when the app is
            // driven by launch arguments for capture sessions.
            print("[SatinComputeRasteriserApp] COPC open failed for \(url.path): \(error)")
            await MainActor.run {
                self.appState.errorMessage = "COPC open failed (\(url.lastPathComponent)): \(error.localizedDescription)"
            }
        }
    }

    private var totalBudgetBytes: Int { max(64, appState.streamingBudgetMB) * 1024 * 1024 }

    /// The total budget in slots. Every source packs the same number of
    /// points and bytes per slot, so the first one's figures serve for all.
    private var totalBudgetSlots: Int {
        guard let info = streams.first?.source.info else { return 0 }
        return max(1, totalBudgetBytes / max(1, info.pointsPerBatch * info.bytesPerPoint))
    }

    public func setStreamingBudget(MB: Int) {
        appState.streamingBudgetMB = MB
        guard !streams.isEmpty else { return }
        // Slot pools are allocated when a file opens and cannot grow, so a
        // budget beyond what the open pools hold means reopening the set.
        // Any one cloud may be handed the whole budget by the demand split.
        let servable = streams.map(\.maxBudgetSlots).min() ?? 0
        if totalBudgetSlots > servable, !lastCOPCURLs.isEmpty {
            loadCOPC(urls: lastCOPCURLs)
        } else {
            StreamedPointCloud.distributeBudget(across: streams, totalSlots: totalBudgetSlots)
        }
    }

    /// Switch the residency policy on the live sources; takes effect on their
    /// next residency tick, with no reopen.
    public func setResidency(_ choice: StreamingResidencyChoice) {
        appState.streamingResidency = choice
        for stream in streams { stream.source.setResidencyPolicy(choice.policy) }
    }

    /// Switch the decode workers' priority on the live sources.
    public func setStreamingFastDecode(_ enabled: Bool) {
        appState.streamingFastDecode = enabled
        for stream in streams {
            stream.source.setDecodeWorkerPriority(enabled ? .userInitiated : .utility)
        }
    }

    /// Set the residency error bound on the live sources; 0 turns it off.
    public func setStreamingDetailBound(_ pixels: Float) {
        appState.streamingDetailBound = pixels
        for stream in streams { stream.setMinimumChunkScreenSize(pixels) }
    }

    /// Close every stream, remove every streaming cloud (and the PLY/fixture
    /// cloud on the first stream) from the rasteriser, and reset the set.
    /// `removePointCloud` is a no-op for a cloud that isn't a child, so the
    /// belt-and-suspenders fixture removal is safe on repeat calls.
    @MainActor
    private func teardownStreamingSet() {
        for stream in streams {
            stream.close()
            rasteriser.removePointCloud(stream.cloud)
        }
        streams.removeAll()
        rasteriser.removePointCloud(pointCloud)
    }

    @MainActor
    private func installStreamingSource(_ source: SwiftPDAL.CopcStreamingPointCloudSource, url: URL, totalBudgetBytes: Int, cloudCount: Int) {
        // The set was already torn down in `loadCOPC(urls:)`; this only appends.
        let isFirst = streams.isEmpty

        // Each cloud starts on an equal share of the budget but gets a pool
        // big enough for the whole of it, so the demand-weighted split can
        // later hand most of the budget to whichever cloud fills the view.
        // Pool memory is only touched as chunks arrive.
        let stream = StreamedPointCloud(
            source: source,
            context: defaultContext,
            budgetBytes: totalBudgetBytes / cloudCount,
            capacityBytes: totalBudgetBytes,
            maxSlots: StreamedPointCloud.defaultMaxSlots / cloudCount,
            label: url.deletingPathExtension().lastPathComponent
        )
        rasteriser.addPointCloud(stream.cloud)
        streams.append(stream)
        if appState.streamingFastDecode {
            source.setDecodeWorkerPriority(.userInitiated)
        }

        // Frame to (and point DoF at) the first cloud of the set. Each dataset
        // is pre-shifted to near-origin, so the others overlap it — fine here.
        if isFirst {
            pointCloud = stream.cloud
            let bounds = stream.shiftedBounds
            frameCamera(toBoundsMin: bounds.min, boundsMax: bounds.max)
        }
    }
    #endif

    /// Set the density cap; 0 turns it off (full fidelity).
    public func setMaxPointsPerPixel(_ value: Float) {
        rasteriser.configuration.maxPointsPerPixel = value
        DispatchQueue.main.async { [appState] in
            appState.maxPointsPerPixel = value
        }
    }

    public func setLODBias(_ bias: Int) {
        rasteriser.configuration.lodBias = bias
        DispatchQueue.main.async { [appState] in
            appState.lodBias = bias
        }
    }

    public func setFrustumCulling(_ enabled: Bool) {
        rasteriser.configuration.enableFrustumCulling = enabled
        DispatchQueue.main.async { [appState] in
            appState.enableFrustumCulling = enabled
        }
    }

    public func setColorizeChunks(_ enabled: Bool) {
        rasteriser.configuration.colorizeChunks = enabled
        DispatchQueue.main.async { [appState] in
            appState.colorizeChunks = enabled
        }
    }

    public func setHoleFillIterations(_ iterations: Int) {
        rasteriser.configuration.holeFillIterations = iterations
        DispatchQueue.main.async { [appState] in
            appState.holeFillIterations = iterations
        }
    }

    public func setLODDither(_ enabled: Bool) {
        rasteriser.configuration.enableLODDither = enabled
        DispatchQueue.main.async { [appState] in
            appState.enableLODDither = enabled
        }
    }

    public func setCLOD(_ enabled: Bool) {
        rasteriser.configuration.enableCLOD = enabled
        DispatchQueue.main.async { [appState] in
            appState.enableCLOD = enabled
        }
    }

    public func setMode(_ mode: ComputeRasteriserMode) {
        rasteriser.configuration.mode = mode
        DispatchQueue.main.async { [appState] in
            appState.mode = mode
        }
    }

    public func setPointSizing(mode: PointSizeMode? = nil, minimum: Float? = nil, maximum: Float? = nil, scale: Float? = nil) {
        if let mode {
            if mode != rasteriser.configuration.pointSizeMode {
                rasteriser.configuration.pointSizeScale = mode == .worldSpace ? 0.01 : 5.0
                rasteriser.configuration.maximumPointSize = mode == .worldSpace ? 64.0 : 5.0
            }
            rasteriser.configuration.pointSizeMode = mode
        }
        if let minimum {
            rasteriser.configuration.minimumPointSize = minimum
        }
        if let maximum {
            rasteriser.configuration.maximumPointSize = maximum
        }
        if let scale {
            rasteriser.configuration.pointSizeScale = scale
        }

        DispatchQueue.main.async { [appState, configuration = rasteriser.configuration] in
            appState.pointSizeMode = configuration.pointSizeMode
            appState.minimumPointSize = configuration.minimumPointSize
            appState.maximumPointSize = configuration.maximumPointSize
            appState.pointSizeScale = configuration.pointSizeScale
        }
    }

    private func frameCamera(to packed: PackedPointCloud) {
        frameCamera(toBoundsMin: packed.boundsMin, boundsMax: packed.boundsMax)
    }

    private func frameCamera(toBoundsMin boundsMin: SIMD3<Float>, boundsMax: SIMD3<Float>) {
        let center = (boundsMin + boundsMax) * 0.5
        let extent = boundsMax - boundsMin
        let radius = max(simd_length(extent) * 0.5, 0.01)
        let distance = radius / max(tan(camera.fov * 0.5 * .pi / 180.0), 0.001)
        let position = center + SIMD3<Float>(0.0, 0.0, distance * 1.35)

        // DoF: focus on the cloud centre by default, size the manual slider to fit.
        cloudCenter = center
        let camDist = simd_length(position - center)
        DispatchQueue.main.async { [appState] in
            appState.dofFocus = camDist
            appState.dofFocusMax = max(camDist * 3, radius * 6)
        }

        cameraController?.disable()
        camera.position = position
        camera.near = max(distance - radius * 3.0, 0.001)
        camera.far = distance + radius * 4.0
        camera.lookAt(target: center)
        cameraController?.defaultDistance = simd_length(position - center)
        cameraController?.defaultPosition = camera.position
        cameraController?.defaultOrientation = camera.orientation
        cameraController?.enable()
    }
}

// MARK: - Depth of field

extension ComputeRasteriserAppRenderer {
    /// Build the DoF passes from the embedded kernels. The displacement pass
    /// scatters out-of-focus points; the tint pass (in coverage / weighted-blended
    /// OIT mode) makes them see-through so they blend instead of hard-occluding.
    func makeDofPasses() {
        guard let jURL = writeTempKernel(Self.dofJitterKernel, name: "DofJitter"),
              let tURL = writeTempKernel(Self.dofTranslucencyKernel, name: "DofTranslucency") else { return }
        let dp = DisplacementPass(rasteriser: rasteriser, kernelURL: jURL, live: false)
        dp.bindUserBuffers = { [weak self] enc in self?.bindDof(enc, user0: DisplacementPass.bufferUser0) }
        displacementPass = dp
        let tp = TintPass(rasteriser: rasteriser, kernelURL: tURL, live: false)
        tp.alphaIsCoverage = true   // translucent defocus (OIT), not a colour mix
        tp.bindUserBuffers = { [weak self] enc in self?.bindDof(enc, user0: TintPass.bufferUser0) }
        tintPass = tp
    }

    /// Encode the DoF passes before the rasteriser draws (so the colour pass sees
    /// this frame's displacement + tint). Disables a pass when its toggle is off.
    func encodeDof(commandBuffer: MTLCommandBuffer) {
        guard appState.dofEnabled else {
            displacementPass?.disable(); tintPass?.disable(); return
        }
        if appState.dofJitter { displacementPass?.encode(commandBuffer: commandBuffer, cloud: pointCloud) }
        else { displacementPass?.disable() }
        if appState.dofTranslucent { tintPass?.encode(commandBuffer: commandBuffer, cloud: pointCloud) }
        else { tintPass?.disable() }
    }

    /// Bind USER0 = per-cloud camera (modelView + focal distance), USER1 = the DoF
    /// params, for whichever pass is encoding. The focus band is a fraction of the
    /// focal distance, so it auto-scales to the loaded cloud.
    private func bindDof(_ enc: MTLComputeCommandEncoder, user0: Int) {
        let fileWorld = pointCloud.files.first?.world ?? matrix_identity_float4x4
        let world = pointCloud.worldMatrix * fileWorld
        let focus = appState.dofAutoFocus ? simd_length(camera.worldPosition - cloudCenter) : appState.dofFocus
        var cam = DofCameraUniforms(
            modelView: camera.viewMatrix * world,
            near: camera.near, far: camera.far, focalDistance: max(focus, 1e-3)
        )
        withUnsafeBytes(of: &cam) { enc.setBytes($0.baseAddress!, length: $0.count, index: user0) }
        var dof = DofParams(
            band: appState.dofBand, falloff: appState.dofFalloff,
            scatter: appState.dofJitter ? appState.dofScatter : 0,
            maxDefocus: appState.dofTranslucent ? appState.dofMaxDefocus : 0
        )
        withUnsafeBytes(of: &dof) { enc.setBytes($0.baseAddress!, length: $0.count, index: user0 + 1) }
    }

    private func writeTempKernel(_ source: String, name: String) -> URL? {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name).metal")
        do {
            try source.write(to: url, atomically: true, encoding: .utf8)
            return url
        } catch {
            DispatchQueue.main.async { [appState] in
                appState.errorMessage = "DoF kernel write failed: \(error.localizedDescription)"
            }
            return nil
        }
    }

    // USER0 = camera, USER1 = DoF params. SCR prepends its preamble before compile.
    private static let dofStructs = """
    typedef struct {
        float4x4 modelView;     // camera.view · cloud.world  (decoded-local → view)
        float    near;
        float    far;
        float    focalDistance; // sharp distance from the camera (view-space units)
    } CameraUniforms;
    typedef struct {
        float band;       // sharp half-band, fraction of focal distance
        float falloff;    // ramp to full effect, fraction of focal distance
        float scatter;    // jitter spread, fraction of focal distance
        float maxDefocus; // transparency cap (1 = can fully vanish)
    } DofParams;
    inline float dofHash1(uint x) {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return float(x) * (1.0 / 4294967296.0);
    }
    inline float3 dofHash3(uint i, uint salt) {
        return float3(dofHash1(i * 747796405u  + salt),
                      dofHash1(i * 2891336453u + salt + 17u),
                      dofHash1(i * 3266489917u + salt + 101u)) * 2.0 - 1.0;
    }
    """

    static let dofJitterKernel = dofStructs + """

    kernel void computeDisplacement(
        SCR_DISPLACEMENT_KERNEL_BUFFERS,
        constant CameraUniforms &cam [[buffer(SCR_DISP_BUF_USER0)]],
        constant DofParams      &dof [[buffer(SCR_DISP_BUF_USER1)]],
        uint id [[thread_position_in_grid]])
    {
        RasterBatch batch; uint pointIndex, localOffset;
        if (!scr_resolveDisplacementThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        const float3 p = scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels);
        const float viewDepth = -(cam.modelView * float4(p, 1.0)).z;
        const float band    = cam.focalDistance * dof.band;
        const float falloff = max(cam.focalDistance * dof.falloff, 1e-3);
        const float coc = saturate((abs(viewDepth - cam.focalDistance) - band) / falloff);
        const float3 dir = dofHash3(pointIndex, 0u);
        displacements[pointIndex] = dir * (coc * coc * cam.focalDistance * dof.scatter);
    }
    """

    static let dofTranslucencyKernel = dofStructs + """

    kernel void computeTint(
        SCR_TINT_KERNEL_BUFFERS,
        constant CameraUniforms &cam [[buffer(SCR_TINT_BUF_USER0)]],
        constant DofParams      &dof [[buffer(SCR_TINT_BUF_USER1)]],
        uint id [[thread_position_in_grid]])
    {
        RasterBatch batch; uint pointIndex, localOffset;
        if (!scr_resolveTintThread(id, _scrInfo, batches, batch, pointIndex, localOffset)) return;
        const float3 p = scr_decodePointAt(pointIndex, batch, xyzLow, xyzMed, xyzHigh, levels);
        const float viewDepth = -(cam.modelView * float4(p, 1.0)).z;
        const float band    = cam.focalDistance * dof.band;
        const float falloff = max(cam.focalDistance * dof.falloff, 1e-3);
        const float coc = saturate((abs(viewDepth - cam.focalDistance) - band) / falloff);
        // alpha = coc → rasteriser composites with coverage = 1 - coc (translucent).
        tints[pointIndex] = float4(0.0, 0.0, 0.0, coc * saturate(dof.maxDefocus));
    }
    """
}
