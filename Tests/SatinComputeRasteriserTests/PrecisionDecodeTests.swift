#if canImport(Metal)
import Foundation
import Metal
import Satin
import simd
import Testing
@testable import SatinComputeRasteriser

// Position decode at each of the three precisions.
//
// A batch's points are stored as three 10-bit-per-axis words and the cull pass
// picks how many of them the draw passes read from the batch's size on screen:
// all three (30 bits) when it spans 10,000 px or more, two (20 bits) from
// 500 px, otherwise one (10 bits). Small test clouds only ever reach the
// 10-bit path, so these tests build a batch that is huge on screen: a few
// far-apart points pin its bounds to a 100-unit slab while the camera looks at
// a small patch of it from close up.
//
// Each case checks two things: the reference decodes every point to within
// one quantisation step of where it was put, and the GPU frame matches the
// reference pixel for pixel. Each view is close enough that dropping the
// finest word it should read would move points by more than a pixel.

private let frameSize = 128
private let slabMin = SIMD3<Float>(0, 0, 0)
private let slabMax = SIMD3<Float>(100, 100, 1)

struct PrecisionCase: Sendable, CustomTestStringConvertible {
    /// The level the cull pass should select: 0 = 30 bits, 1 = 20, 2+ = 10.
    let level: Int
    let bits: Int
    /// Centre of the patch of points, kept clear of the slab centre so that
    /// every stored word varies.
    let patchCentre: SIMD2<Float>
    /// Camera height above the patch; sets how large the slab is on screen.
    let distance: Float

    var testDescription: String { "\(bits)-bit decode" }
}

private let precisionCases = [
    PrecisionCase(level: 0, bits: 30, patchCentre: SIMD2<Float>(3.2, 6.1), distance: 0.005),
    PrecisionCase(level: 1, bits: 20, patchCentre: SIMD2<Float>(30, 60), distance: 10),
    PrecisionCase(level: 2, bits: 10, patchCentre: SIMD2<Float>(45, 55), distance: 60),
]

@Test(arguments: precisionCases)
func decodeMatchesSourceAndCPUReference(_ testCase: PrecisionCase) throws {
    let context = try makeReferenceContext()
    let distance = testCase.distance
    let patchCentre = SIMD3<Float>(testCase.patchCentre.x, testCase.patchCentre.y, 0.5)

    let camera = PerspectiveCamera(
        context: context,
        position: patchCentre + SIMD3<Float>(0, 0, distance),
        near: distance / 10, far: distance * 10, fov: 45
    )
    camera.lookAt(target: patchCentre)

    var generator = SeededGenerator(seed: 0xDEC0DE &+ UInt64(testCase.bits))
    var positions: [SIMD3<Float>] = []
    for corner in 0 ..< 8 {
        positions.append(SIMD3<Float>(
            corner & 1 == 0 ? slabMin.x : slabMax.x,
            corner & 2 == 0 ? slabMin.y : slabMax.y,
            corner & 4 == 0 ? slabMin.z : slabMax.z
        ))
    }
    let halfExtent = SIMD3<Float>(0.25 * distance, 0.25 * distance, min(0.2 * distance, 0.3))
    for _ in 0 ..< 1500 {
        positions.append(patchCentre + halfExtent * SIMD3<Float>(
            generator.next(in: -1 ... 1), generator.next(in: -1 ... 1), generator.next(in: -1 ... 1)
        ))
    }
    let colors = positions.map { _ in SIMD4<Float>(generator.nextUnit(), generator.nextUnit(), generator.nextUnit(), 1) }

    // One batch, so the corner points pin its bounds to the slab.
    let packed = try ReferenceFixture.settle(
        positions: positions, colors: colors, pointsPerBatch: 4096, size: frameSize, camera: camera
    )
    #expect(packed.batchCount == 1)
    let batch = packed.batches[0]
    #expect(SIMD3<Float>(batch.minX, batch.minY, batch.minZ) == slabMin)
    #expect(SIMD3<Float>(batch.maxX, batch.maxY, batch.maxZ) == slabMax)

    let level = NearestPointCPUReference.precisionLevel(
        batch: batch, file: packed.files[0],
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix,
        imageSize: SIMD2<Int32>(Int32(frameSize), Int32(frameSize))
    )
    #expect(min(level, 2) == testCase.level, "view selects precision level \(level), expected \(testCase.level)")

    // Decoding truncates, so a point comes back at most one step below where
    // it was put. Float32 cannot resolve a 30-bit step across a 100-unit batch,
    // hence the floor on the step.
    let step = simd_max((slabMax - slabMin) / Float(1 << testCase.bits), SIMD3<Float>(repeating: 2e-5))
    var worst = SIMD3<Float>.zero
    for index in 0 ..< packed.pointCount {
        let decoded = NearestPointCPUReference.decodePoint(pointIndex: index, batch: batch, packed: packed, level: level)
        worst = simd_max(worst, abs(decoded - packed.orderedPositions[index]))
    }
    #expect(all(worst .<= step), "decoded positions are off by up to \(worst), step is \(step)")
    if testCase.bits < 30 {
        // And no better than the precision claimed, or the view is not
        // exercising this path.
        #expect(worst.x > step.x / 4 && worst.y > step.y / 4, "decode error \(worst) is too small for a \(testCase.bits)-bit step \(step)")
    }

    let reference = NearestPointCPUReference.render(
        packed: packed, width: frameSize, height: frameSize,
        viewMatrix: camera.viewMatrix, projectionMatrix: camera.projectionMatrix
    )
    let covered = reference.indices.filter { $0 != UInt32.max }.count
    #expect(covered > 300, "patch should cover many pixels, got \(covered)")

    // The view must be close enough that the finest word matters: the step of
    // the next-coarser precision spans more than a pixel.
    if testCase.bits > 10 {
        let pixelsPerUnit = Float(frameSize) * 0.5 * camera.projectionMatrix[1][1] / distance
        let coarserStep = (slabMax.x - slabMin.x) / Float(1 << (testCase.bits - 10))
        #expect(coarserStep * pixelsPerUnit > 1, "a \(testCase.bits - 10)-bit decode would be indistinguishable in this view")
    }

    let scene = ReferenceScene(
        context: context, packed: packed, camera: camera, size: frameSize,
        configuration: referenceConfiguration(mode: .nearestPoint)
    )
    let diff = mismatches(try scene.nearestIndices(), reference.indices, width: frameSize)
    #expect(diff.count == 0, "GPU vs reference point index differs at \(diff.count) pixels: \(diff.sample)")
}
#endif
