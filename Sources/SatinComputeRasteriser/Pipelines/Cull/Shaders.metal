// Batch culling + precision-level selection, run once per frame per cloud.
// Output feeds an indirect dispatch so depth/color/nearest passes only launch
// threadgroups for surviving batches. Pattern mirrors upstream
// compute_rasterizer (Schuetz et al.) and the Magnopus point-cloud write-up.
#include "../Common.metal"

// batchCount is per-cloud (per dispatch), so it lives at Custom4 via setBytes
// instead of in CullUniforms: every cloud's dispatch in a frame shares one
// uniform ring slot, which must therefore hold only per-frame values.
//
// ⚠️ No inline `//` comments INSIDE this struct — Satin's uniform parser drops
// the field after a comment (set() silently no-ops). Document fields above it.
// `maxPointsPerPixel`: density cap for the draw passes, in splats per pixel of
// a batch's projected footprint; 0 disables it (see densityLodThreshold).
// `lodDither`: mirrors the draw passes' flag, which decides whether a
// fractional threshold subsamples a level or drops it whole.
// The point-size fields mirror the draw passes' so the cap can account for
// how many pixels each splat covers.
struct CullUniforms {
    int2 screenSize;
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    int enableFrustumCulling;
    int lodBias;
    int enableCLOD;
    float maxPointsPerPixel;
    int lodDither;
    int pointSizeMode;
    float minimumPointSize;
    float maximumPointSize;
    float pointSizeScale;
};

struct BatchFootprint {
    float area;
    float splatPixels;
};

// On-screen area, in pixels, of the batch's bounding box, and the number of
// pixels one of its splats covers. The three box edges are projected with the
// perspective scale at the box's nearest depth and the area of the resulting
// hexagon is the sum of the three projected face parallelograms; the splat is
// sized at the box's farthest point. Both choices err towards keeping more
// points. `area` is negative when the box reaches the camera plane, where no
// finite estimate holds.
inline BatchFootprint projectedBatchFootprint(RasterBatch batch, RasterFile file, CullUniforms uniforms) {
    const float4x4 viewMatrix = uniforms.viewMatrix;
    const float4x4 projectionMatrix = uniforms.projectionMatrix;
    const int2 screenSize = uniforms.screenSize;
    BatchFootprint footprint;
    footprint.area = -1.0;
    footprint.splatPixels = 1.0;

    const float3 size = batchSize(batch);
    const float4x4 modelView = viewMatrix * file.world;
    const float3 ex = modelView[0].xyz * size.x;
    const float3 ey = modelView[1].xyz * size.y;
    const float3 ez = modelView[2].xyz * size.z;

    const float3 center = (modelView * float4((batchMin(batch) + batchMax(batch)) * 0.5, 1.0)).xyz;
    float2 scale = 0.5 * float2(screenSize) * float2(projectionMatrix[0][0], projectionMatrix[1][1]);
    if (projectionMatrix[3][3] != 1.0) {
        const float halfDepth = 0.5 * (abs(ex.z) + abs(ey.z) + abs(ez.z));
        const float nearestDepth = -center.z - halfDepth;
        if (nearestDepth <= 0.000001) {
            return footprint;
        }
        scale /= nearestDepth;
    }

    const float2 a = ex.xy * scale;
    const float2 b = ey.xy * scale;
    const float2 c = ez.xy * scale;
    const float area = abs(a.x * b.y - a.y * b.x) + abs(b.x * c.y - b.y * c.x) + abs(a.x * c.y - a.y * c.x);
    // An edge-on box projects to (almost) a line but its points still cover a
    // row of pixels, so never go below a one-pixel-wide strip of its length.
    const float span = length(a) + length(b) + length(c);
    footprint.area = min(max(area, span) + 1.0, float(screenSize.x) * float(screenSize.y));

    const float halfDiagonal = 0.5 * length(ex + ey + ez);
    const float3 farthest = center + normalize(center) * halfDiagonal;
    const int radius = footprintRadiusForPointSize(pointSizeInPixels(
        farthest, projectionMatrix, screenSize,
        uniforms.pointSizeMode, uniforms.minimumPointSize, uniforms.maximumPointSize, uniforms.pointSizeScale
    ));
    // insidePointFootprint accepts offsets within radius + 0.5 of the centre.
    if (radius > 0) {
        const float r = float(radius) + 0.5;
        footprint.splatPixels = M_PI_F * r * r;
    }
    return footprint;
}

// Share of a `budget` (splats per pixel) left for one layer of an additive LOD
// hierarchy once its ancestors are accounted for. Each octree level of a
// surface is about 4x as dense as its parent, so the `depth` levels above a
// layer of density `density` together contribute density/4 + density/16 + …
// = density * (1 - 4^-depth) / 3 over the same pixels. The layer gets what
// remains: everything while the stack is under budget, a shrinking share as it
// fills, and nothing once the ancestors alone reach it. The root has no
// ancestors and so always keeps up to the whole budget.
inline float additiveLayerAllowance(float budget, float density, uint depth) {
    const float ancestors = density * (1.0 - exp2(-2.0 * float(depth))) / 3.0;
    return max(budget - ancestors, 0.0);
}

// cum[level] for a level-bucketed batch: points with LOD level <= `level`.
inline uint batchLodCumulative(RasterBatch batch, int level) {
    const uint words[4] = { batch.lodCum01, batch.lodCum23, batch.lodCum45, batch.lodCum67 };
    const uint word = words[level >> 1];
    return ((level & 1) != 0) ? (word >> 16) : (word & 0xffffu);
}

// The LOD threshold at which the draw passes keep about `targetPoints` of the
// batch. They keep a point of level L when `dither < threshold - L + 0.5` with
// dither uniform in [0, 1), so every level below the threshold's is drawn
// whole and the marginal level is subsampled evenly by the fractional part.
// Walking the cumulative counts therefore inverts "how many survive" exactly.
// With dither off the marginal level is all-or-nothing; it is kept whole so a
// small distant batch thins out instead of vanishing.
inline float densityLodThreshold(float targetPoints, RasterBatch batch, bool dither) {
    uint below = 0u;
    for (int level = 0; level < 8; level++) {
        const uint through = batchLodCumulative(batch, level);
        const float inLevel = float(through - below);
        const float remaining = targetPoints - float(below);
        if (inLevel > 0.0 && remaining < inLevel) {
            return dither ? float(level) + remaining / inLevel - 0.5 : float(level) + 0.5;
        }
        below = through;
    }
    return 99.0;
}

kernel void cullUpdate(
    constant CullUniforms &uniforms [[buffer(ComputeBufferUniforms)]],
    device const RasterBatch *batches [[buffer(ComputeBufferCustom0)]],
    device const RasterFile *files [[buffer(ComputeBufferCustom1)]],
    device VisibleBatch *visible [[buffer(ComputeBufferCustom2)]],
    device atomic_uint *counter [[buffer(ComputeBufferCustom3)]],
    constant int &batchCount [[buffer(ComputeBufferCustom4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= uint(batchCount)) {
        return;
    }

    const RasterBatch batch = batches[gid];
    // Residency gate: streaming sources mark non-resident slots with state == 0.
    if (batch.state == 0) {
        return;
    }
    const RasterFile file = files[batch.fileIndex];

    if (uniforms.enableFrustumCulling != 0) {
        const float3 wgMin = batchMin(batch);
        const float3 wgMax = batchMax(batch);
        if (!intersectsFrustum(file.transformFrustum, wgMin, wgMax)) {
            return;
        }
    }

    const float pixelSize = pixelSizeOnScreen(batch, file, uniforms.viewMatrix, uniforms.projectionMatrix, uniforms.screenSize);
    int level;
    if (pixelSize < 100.0) level = 4;
    else if (pixelSize < 200.0) level = 3;
    else if (pixelSize < 500.0) level = 2;
    else if (pixelSize < 10000.0) level = 1;
    else level = 0;

    // CLOD off: sentinel that's always ≥ dither(1.0) + pointLevel(7) + 0.5,
    // so the depth/color/nearest passes' `dither >= lodThreshold - pointLevel + 0.5`
    // test never culls.
    float lodThreshold = (uniforms.enableCLOD != 0)
        ? max(0.0, lodThresholdFromPixelSize(pixelSize, uniforms.lodBias))
        : 99.0;

    // Level-bucketed batches store points level-ascending with cumulative
    // counts in lodCum01..67, so the draw passes only need the survivor
    // prefix: the keep-test `dither < lodThreshold - pointLevel + 0.5` with
    // dither in [0,1) can only pass when pointLevel < lodThreshold + 0.5,
    // i.e. within cum[Lmax]. Legacy batches (lodCum67 == 0, since
    // cum7 == numPoints > 0 when bucketed) draw the full range as before.
    uint activePoints = batch.numPoints;
    if (batch.lodCum67 != 0u) {
        // Density cap: a batch whose splats would cover its pixels more than
        // `maxPointsPerPixel` times over is thinned until they don't. The
        // pixel-size ramp above stays as an upper bound, so this only ever
        // removes work.
        if (uniforms.enableCLOD != 0 && uniforms.maxPointsPerPixel > 0.0) {
            const BatchFootprint footprint = projectedBatchFootprint(batch, file, uniforms);
            if (footprint.area > 0.0) {
                const float pixels = footprint.area / footprint.splatPixels;
                float allowed = uniforms.maxPointsPerPixel;
                if (batch.additiveLodDepth != 0u) {
                    allowed = additiveLayerAllowance(allowed, float(batch.numPoints) / pixels, batch.additiveLodDepth - 1u);
                    // Ancestors already saturate these pixels.
                    if (allowed <= 0.0) {
                        return;
                    }
                }
                lodThreshold = min(lodThreshold, densityLodThreshold(allowed * pixels, batch, uniforms.lodDither != 0));
            }
        }
        const int lmax = clamp(int(floor(lodThreshold + 0.5)), 0, 7);
        activePoints = batchLodCumulative(batch, lmax);
    }
    if (activePoints == 0u) {
        return;
    }
    const uint slot = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    visible[slot].batchIndex = gid;
    visible[slot].level = level;
    visible[slot].lodThreshold = lodThreshold;
    visible[slot].activePoints = activePoints;
}
