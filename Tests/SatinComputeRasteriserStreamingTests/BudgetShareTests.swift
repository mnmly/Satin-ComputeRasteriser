import Testing
@testable import SatinComputeRasteriserStreaming

// The arithmetic behind StreamedPointCloud.distributeBudget(across:totalSlots:floorFraction:).

@Test func budgetSplitsEquallyBeforeAnyDemandIsKnown() {
    let shares = StreamedPointCloud.budgetShares(
        demands: [0, 0, 0], capacities: [10_000, 10_000, 10_000], totalSlots: 3_000, floorFraction: 0.1
    )
    #expect(shares == [1_000, 1_000, 1_000])
}

@Test func budgetFollowsDemandAboveTheFloor() {
    let shares = StreamedPointCloud.budgetShares(
        demands: [90_000, 10_000], capacities: [50_000, 50_000], totalSlots: 10_000, floorFraction: 0.1
    )
    // Floor is 10% of an equal split (500 each); the other 9 000 go 9:1.
    #expect(shares == [500 + 8_100, 500 + 900])
    #expect(shares.reduce(0, +) <= 10_000)
}

@Test func cloudOutOfViewKeepsOnlyItsFloor() {
    let shares = StreamedPointCloud.budgetShares(
        demands: [40_000, 0], capacities: [50_000, 50_000], totalSlots: 10_000, floorFraction: 0.1
    )
    #expect(shares[1] == 500)
    #expect(shares[0] == 9_500)
}

@Test func noCloudGetsMoreThanItAsksFor() {
    // Together the clouds want less than the budget; the rest stays unspent
    // rather than being pushed onto sources that have nothing to load.
    let shares = StreamedPointCloud.budgetShares(
        demands: [1_000, 3_000], capacities: [50_000, 50_000], totalSlots: 10_000, floorFraction: 0.1
    )
    #expect(shares == [1_000, 3_000])
}

@Test func whatAFullPoolCannotTakeGoesToTheOthers() {
    let shares = StreamedPointCloud.budgetShares(
        demands: [100_000, 100_000], capacities: [2_000, 50_000], totalSlots: 10_000, floorFraction: 0.1
    )
    #expect(shares[0] == 2_000)
    #expect(shares[1] <= 8_000 && shares[1] > 7_900)
}
