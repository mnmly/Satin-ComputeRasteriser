#if canImport(Metal)
import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinComputeRasteriser

// Whole-frame comparison of both render modes with the CPU reference, on a
// cloud that spans several batches and overlaps itself in depth. Any change to
// how points are stored, decoded, projected, depth-tested or resolved shows up
// here as differing pixels.

private let frameSize = 128
private let background = SIMD4<Float>(0.2, 0.4, 0.6, 1)
private let backgroundBytes: [UInt8] = [51, 102, 153, 0]

private func obliqueCamera(context: Context) -> PerspectiveCamera {
    let camera = PerspectiveCamera(context: context, position: SIMD3<Float>(0.5, 0.4, 2.4), near: 0.1, far: 100, fov: 45)
    camera.lookAt(target: .zero)
    return camera
}

/// Random points filling a unit cube, coloured at random, in several batches.
private func settledCube(camera: Camera, depthTolerance: Float? = nil) throws -> PackedPointCloud {
    var generator = SeededGenerator(seed: 0x5A71)
    var positions: [SIMD3<Float>] = []
    var colors: [SIMD4<Float>] = []
    for _ in 0 ..< 6000 {
        positions.append(SIMD3<Float>(
            generator.next(in: -0.5 ... 0.5), generator.next(in: -0.5 ... 0.5), generator.next(in: -0.5 ... 0.5)
        ))
        colors.append(SIMD4<Float>(generator.nextUnit(), generator.nextUnit(), generator.nextUnit(), 1))
    }
    return try ReferenceFixture.settle(
        positions: positions, colors: colors, pointsPerBatch: 512,
        size: frameSize, camera: camera, depthTolerance: depthTolerance
    )
}

@Test func nearestPointFrameMatchesCPUReference() throws {
    let context = try makeReferenceContext()
    let camera = obliqueCamera(context: context)
    let packed = try settledCube(camera: camera)
    #expect(packed.batchCount > 4, "fixture should span several batches")

    let reference = NearestPointCPUReference.render(
        packed: packed, width: frameSize, height: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix
    )
    let covered = reference.indices.filter { $0 != UInt32.max }.count
    #expect(covered > 1500, "fixture should cover a good part of the frame, got \(covered) pixels")
    #expect(covered < packed.pointCount, "fixture should have points hidden behind others")

    let scene = ReferenceScene(
        context: context, packed: packed, camera: camera, size: frameSize,
        configuration: referenceConfiguration(mode: .nearestPoint, backgroundColor: background)
    )

    let indexDiff = mismatches(try scene.nearestIndices(), reference.indices, width: frameSize)
    #expect(indexDiff.count == 0, "GPU vs reference point index differs at \(indexDiff.count) pixels: \(indexDiff.sample)")

    var expected: [UInt8] = []
    expected.reserveCapacity(frameSize * frameSize * 4)
    for index in reference.indices {
        if index == UInt32.max {
            expected.append(contentsOf: backgroundBytes)
        } else {
            let color = packed.colors[Int(index)]
            expected.append(contentsOf: [UInt8(color & 0xff), UInt8((color >> 8) & 0xff), UInt8((color >> 16) & 0xff), 255])
        }
    }
    let colorDiff = mismatches(try scene.renderRGBA(), expected, width: frameSize * 4)
    #expect(colorDiff.count == 0, "GPU vs reference colour differs at \(colorDiff.count) bytes: \(colorDiff.sample)")
}

@Test func highQualityAverageFrameMatchesCPUReference() throws {
    let context = try makeReferenceContext()
    let camera = obliqueCamera(context: context)
    // Wide enough that many pixels average several points, narrow enough that
    // others reject the points behind the front one.
    let depthTolerance: Float = 0.05
    let packed = try settledCube(camera: camera, depthTolerance: depthTolerance)

    let reference = NearestPointCPUReference.renderHighQualityAverage(
        packed: packed, width: frameSize, height: frameSize, depthTolerance: depthTolerance,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix
    )
    let projected = NearestPointCPUReference.projectedPoints(
        packed: packed, width: frameSize, height: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix
    )
    let contributing = reference.counts.reduce(0) { $0 + Int($1) }
    #expect(reference.counts.filter { $0 > 1 }.count > 200, "fixture should average several points in many pixels")
    #expect(contributing < projected.count, "fixture should have points rejected by the depth tolerance")

    let scene = ReferenceScene(
        context: context, packed: packed, camera: camera, size: frameSize,
        configuration: referenceConfiguration(mode: .highQualityAverage, depthTolerance: depthTolerance, backgroundColor: background)
    )
    let rendered = try scene.renderRGBA()

    var wrong = 0
    var sample: [String] = []
    for pixel in 0 ..< frameSize * frameSize {
        let actual = Array(rendered[pixel * 4 ..< pixel * 4 + 4])
        let count = reference.counts[pixel]
        var matches: Bool
        var expectedText: String
        if count == 0 {
            matches = actual == backgroundBytes
            expectedText = "\(backgroundBytes)"
        } else {
            // The resolve divides in float and the texture rounds to 8 bits, so
            // allow the last bit.
            let mean = SIMD3<Float>(reference.sums[pixel]) / Float(count)
            matches = actual[3] == 255
            for channel in 0 ..< 3 where abs(Float(actual[channel]) - mean[channel]) > 1 {
                matches = false
            }
            expectedText = "\(mean) from \(count) points"
        }
        if !matches {
            wrong += 1
            if sample.count < 5 {
                sample.append("(\(pixel % frameSize), \(pixel / frameSize)): \(actual) vs \(expectedText)")
            }
        }
    }
    #expect(wrong == 0, "GPU vs reference differs at \(wrong) pixels: \(sample.joined(separator: "; "))")
}
#endif
