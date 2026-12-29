import Foundation
import simd

struct NearestPointCPUReferenceResult: Sendable {
    var depths: [UInt32]
    var indices: [UInt32]

    func colorBuffer(from colors: [UInt32], background: UInt32 = 0) -> [UInt32] {
        indices.map { index in
            index == UInt32.max ? background : colors[Int(index)]
        }
    }
}

/// Per-pixel colour sums of the high-quality-average mode: every point within
/// the depth tolerance of its pixel's front-most point contributes its colour.
struct HighQualityAverageCPUReferenceResult: Sendable {
    var sums: [SIMD3<UInt32>]
    var counts: [UInt32]
}

/// One point of a ``PackedPointCloud`` as the draw passes see it for a given
/// camera: the pixel it lands on and its depth.
struct CPUReferenceProjectedPoint: Sendable {
    var pointIndex: UInt32
    /// Row-major index into the frame, row 0 at the top.
    var pixelIndex: Int
    /// Continuous pixel position before truncation, y up.
    var pixelPosition: SIMD2<Float>
    var ndcZ: Float
    var depth: UInt32
}

/// CPU model of the rasteriser's point passes for one-pixel points with LOD
/// off, used as the reference the GPU output is tested against.
enum NearestPointCPUReference {
    /// Every point of `packed` that lands inside the frame, projected the way
    /// the rasteriser does: `projectionMatrix · viewMatrix · modelMatrix ·
    /// file.world`, mirroring `ComputeRasteriserPointCloud.updateFiles`.
    static func projectedPoints(
        packed: PackedPointCloud,
        width: Int,
        height: Int,
        viewMatrix: simd_float4x4 = matrix_identity_float4x4,
        projectionMatrix: simd_float4x4 = matrix_identity_float4x4,
        modelMatrix: simd_float4x4 = matrix_identity_float4x4,
        enableFrustumCulling: Bool = false
    ) -> [CPUReferenceProjectedPoint] {
        guard width > 0, height > 0 else { return [] }
        var projected: [CPUReferenceProjectedPoint] = []
        let viewProjection = simd_mul(projectionMatrix, viewMatrix)

        for batch in packed.batches {
            var file = packed.files[Int(batch.fileIndex)]
            file.world = simd_mul(modelMatrix, file.world)
            file.transform = simd_mul(viewProjection, file.world)
            file.transformFrustum = file.transform

            let batchMin = SIMD3<Float>(batch.minX, batch.minY, batch.minZ)
            let batchMax = SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ)
            if enableFrustumCulling, !intersectsFrustum(file.transformFrustum, batchMin: batchMin, batchMax: batchMax) {
                continue
            }

            let level = precisionLevel(
                batch: batch,
                file: file,
                viewMatrix: viewMatrix,
                projectionMatrix: projectionMatrix,
                imageSize: SIMD2<Int32>(Int32(width), Int32(height))
            )

            for localIndex in 0 ..< Int(batch.numPoints) {
                let pointIndex = Int(batch.firstPoint) + localIndex
                let point = decodePoint(pointIndex: pointIndex, batch: batch, packed: packed, level: level)
                let clip = simd_mul(file.transform, SIMD4<Float>(point, 1.0))
                if clip.w <= 0.0 {
                    continue
                }

                let ndc = SIMD3<Float>(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
                if ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z <= 0.0 || ndc.z > 1.0 {
                    continue
                }

                let pixelPosition = SIMD2<Float>(
                    (ndc.x * 0.5 + 0.5) * Float(width),
                    (ndc.y * 0.5 + 0.5) * Float(height)
                )
                let pixelCoord = SIMD2<Int32>(Int32(pixelPosition.x), Int32(pixelPosition.y))
                if pixelCoord.x < 0 || pixelCoord.x >= width || pixelCoord.y < 0 || pixelCoord.y >= height {
                    continue
                }

                projected.append(CPUReferenceProjectedPoint(
                    pointIndex: UInt32(pointIndex),
                    pixelIndex: (height - 1 - Int(pixelCoord.y)) * width + Int(pixelCoord.x),
                    pixelPosition: pixelPosition,
                    ndcZ: ndc.z,
                    depth: depthToUIntReverseZ(ndc.z)
                ))
            }
        }
        return projected
    }

    /// The `.nearestPoint` mode: per pixel, the front-most point's depth and
    /// index, the lowest index winning a depth tie.
    static func render(
        packed: PackedPointCloud,
        width: Int,
        height: Int,
        viewMatrix: simd_float4x4 = matrix_identity_float4x4,
        projectionMatrix: simd_float4x4 = matrix_identity_float4x4,
        modelMatrix: simd_float4x4 = matrix_identity_float4x4,
        enableFrustumCulling: Bool = false
    ) -> NearestPointCPUReferenceResult {
        let pixelCount = max(width, 0) * max(height, 0)
        var depths = Array(repeating: UInt32(0), count: pixelCount)
        var indices = Array(repeating: UInt32.max, count: pixelCount)

        let projected = projectedPoints(
            packed: packed, width: width, height: height,
            viewMatrix: viewMatrix, projectionMatrix: projectionMatrix,
            modelMatrix: modelMatrix, enableFrustumCulling: enableFrustumCulling
        )
        for point in projected {
            if point.depth > depths[point.pixelIndex] {
                depths[point.pixelIndex] = point.depth
                indices[point.pixelIndex] = point.pointIndex
            } else if point.depth == depths[point.pixelIndex] {
                indices[point.pixelIndex] = min(indices[point.pixelIndex], point.pointIndex)
            }
        }

        return NearestPointCPUReferenceResult(depths: depths, indices: indices)
    }

    /// The `.highQualityAverage` mode: the depth pass keeps each pixel's
    /// front-most depth, then the colour pass sums every point whose depth is
    /// within `depthTolerance` of it.
    static func renderHighQualityAverage(
        packed: PackedPointCloud,
        width: Int,
        height: Int,
        depthTolerance: Float,
        viewMatrix: simd_float4x4 = matrix_identity_float4x4,
        projectionMatrix: simd_float4x4 = matrix_identity_float4x4,
        modelMatrix: simd_float4x4 = matrix_identity_float4x4,
        enableFrustumCulling: Bool = false
    ) -> HighQualityAverageCPUReferenceResult {
        let pixelCount = max(width, 0) * max(height, 0)
        var depths = Array(repeating: UInt32(0), count: pixelCount)
        var sums = Array(repeating: SIMD3<UInt32>.zero, count: pixelCount)
        var counts = Array(repeating: UInt32(0), count: pixelCount)

        let projected = projectedPoints(
            packed: packed, width: width, height: height,
            viewMatrix: viewMatrix, projectionMatrix: projectionMatrix,
            modelMatrix: modelMatrix, enableFrustumCulling: enableFrustumCulling
        )
        for point in projected {
            depths[point.pixelIndex] = max(depths[point.pixelIndex], point.depth)
        }
        for point in projected {
            let closest = depths[point.pixelIndex]
            if closest == 0 { continue }
            let closestDepth = Float(closest) / Float(UInt32.max - 1)
            if point.ndcZ < closestDepth * (1.0 - depthTolerance) { continue }
            let color = packed.colors[Int(point.pointIndex)]
            sums[point.pixelIndex] &+= SIMD3<UInt32>(color & 0xff, (color >> 8) & 0xff, (color >> 16) & 0xff)
            counts[point.pixelIndex] += 1
        }

        return HighQualityAverageCPUReferenceResult(sums: sums, counts: counts)
    }

    private static func depthToUIntReverseZ(_ ndcZ: Float) -> UInt32 {
        UInt32(min(max(ndcZ, 0.0), 1.0) * Float(UInt32.max - 1))
    }

    static func decodePoint(pointIndex: Int, batch: RasterBatch, packed: PackedPointCloud, level: Int) -> SIMD3<Float> {
        let batchMin = SIMD3<Float>(batch.minX, batch.minY, batch.minZ)
        let batchMax = SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ)
        let batchSize = max(batchMax - batchMin, SIMD3<Float>(repeating: 0.000001))

        if level == 0 {
            let low = packed.xyzLow[pointIndex]
            let med = packed.xyzMed[pointIndex]
            let high = packed.xyzHigh[pointIndex]
            let x = (unpack10(low, shift: 0) << 20) | (unpack10(med, shift: 0) << 10) | unpack10(high, shift: 0)
            let y = (unpack10(low, shift: 10) << 20) | (unpack10(med, shift: 10) << 10) | unpack10(high, shift: 10)
            let z = (unpack10(low, shift: 20) << 20) | (unpack10(med, shift: 20) << 10) | unpack10(high, shift: 20)
            return SIMD3<Float>(Float(x), Float(y), Float(z)) * (batchSize / Float(computeRasteriserSteps30Bit)) + batchMin
        }

        if level == 1 {
            let low = packed.xyzLow[pointIndex]
            let med = packed.xyzMed[pointIndex]
            let x = (unpack10(low, shift: 0) << 10) | unpack10(med, shift: 0)
            let y = (unpack10(low, shift: 10) << 10) | unpack10(med, shift: 10)
            let z = (unpack10(low, shift: 20) << 10) | unpack10(med, shift: 20)
            return SIMD3<Float>(Float(x), Float(y), Float(z)) * (batchSize / 1_048_576.0) + batchMin
        }

        let low = packed.xyzLow[pointIndex]
        let x = unpack10(low, shift: 0)
        let y = unpack10(low, shift: 10)
        let z = unpack10(low, shift: 20)
        return SIMD3<Float>(Float(x), Float(y), Float(z)) * (batchSize / 1_024.0) + batchMin
    }

    private static func unpack10(_ encoded: UInt32, shift: UInt32) -> UInt32 {
        (encoded >> shift) & computeRasteriserMask10Bit
    }

    static func precisionLevel(
        batch: RasterBatch,
        file: RasterFile,
        viewMatrix: simd_float4x4,
        projectionMatrix: simd_float4x4,
        imageSize: SIMD2<Int32>
    ) -> Int {
        let wgMin = SIMD3<Float>(batch.minX, batch.minY, batch.minZ)
        let wgMax = SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ)
        let wgCenter = (wgMin + wgMax) * 0.5
        let wgRadius = simd_distance(wgMin, wgMax)

        let viewCenter = simd_mul(simd_mul(viewMatrix, file.world), SIMD4<Float>(wgCenter, 1.0))
        let viewEdge = viewCenter + SIMD4<Float>(wgRadius, 0.0, 0.0, 0.0)
        var projCenter = simd_mul(projectionMatrix, viewCenter)
        var projEdge = simd_mul(projectionMatrix, viewEdge)

        projCenter.x /= max(abs(projCenter.w), 0.000001)
        projCenter.y /= max(abs(projCenter.w), 0.000001)
        projEdge.x /= max(abs(projEdge.w), 0.000001)
        projEdge.y /= max(abs(projEdge.w), 0.000001)

        let screenCenter = SIMD2<Float>(Float(imageSize.x), Float(imageSize.y)) * (SIMD2<Float>(projCenter.x, projCenter.y) + 1.0) * 0.5
        let screenEdge = SIMD2<Float>(Float(imageSize.x), Float(imageSize.y)) * (SIMD2<Float>(projEdge.x, projEdge.y) + 1.0) * 0.5
        let pixelSize = simd_distance(screenEdge, screenCenter)

        if pixelSize < 100.0 { return 4 }
        if pixelSize < 200.0 { return 3 }
        if pixelSize < 500.0 { return 2 }
        if pixelSize < 10000.0 { return 1 }
        return 0
    }

    private static func intersectsFrustum(_ m: simd_float4x4, batchMin: SIMD3<Float>, batchMax: SIMD3<Float>) -> Bool {
        let planes = [
            makePlane(m[0][3] - m[0][0], m[1][3] - m[1][0], m[2][3] - m[2][0], m[3][3] - m[3][0]),
            makePlane(m[0][3] + m[0][0], m[1][3] + m[1][0], m[2][3] + m[2][0], m[3][3] + m[3][0]),
            makePlane(m[0][3] + m[0][1], m[1][3] + m[1][1], m[2][3] + m[2][1], m[3][3] + m[3][1]),
            makePlane(m[0][3] - m[0][1], m[1][3] - m[1][1], m[2][3] - m[2][1], m[3][3] - m[3][1]),
            makePlane(m[0][3] - m[0][2], m[1][3] - m[1][2], m[2][3] - m[2][2], m[3][3] - m[3][2]),
            // Near plane uses Metal's z ∈ [0,1] clip convention (just the z row),
            // not OpenGL's z ∈ [-1,1] form. Mirrors intersectsFrustum in Common.metal.
            makePlane(m[0][2], m[1][2], m[2][2], m[3][2]),
        ]

        for plane in planes {
            let p = SIMD3<Float>(
                plane.normal.x > 0.0 ? batchMax.x : batchMin.x,
                plane.normal.y > 0.0 ? batchMax.y : batchMin.y,
                plane.normal.z > 0.0 ? batchMax.z : batchMin.z
            )
            if simd_dot(plane.normal, p) + plane.offset < 0.0 {
                return false
            }
        }
        return true
    }

    private static func makePlane(_ x: Float, _ y: Float, _ z: Float, _ w: Float) -> (normal: SIMD3<Float>, offset: Float) {
        let length = max(simd_length(SIMD3<Float>(x, y, z)), 0.000001)
        return (SIMD3<Float>(x, y, z) / length, w / length)
    }
}
