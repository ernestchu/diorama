import Testing

@testable import DioramaCore

/// The edge glow's acceleration: the plan's strongest over the look-ahead, either way, with its sign.
@Test func planAccelLooksAhead() {
  let t = Diorama.tIdxs
  // gentle now, braking hard from 1.5 s, speeding up from 4 s
  let pa = t.map { $0 < 1.5 ? 0.2 : $0 < 4 ? -2.5 : 1.0 }
  #expect(Diorama.planAccel(within: 0, pa) == 0.2)
  #expect(Diorama.planAccel(within: 1, pa) == 0.2)
  #expect(Diorama.planAccel(within: 2, pa) == -2.5)
  #expect(Diorama.planAccel(within: 10, pa) == -2.5)
  // between two points the look-ahead's own end counts, interpolated
  let ramp = t.map { -$0 }
  #expect(abs(Diorama.planAccel(within: 1.2, ramp) + 1.2) < 1e-9)
  // no plan: the first value, or nothing
  #expect(Diorama.planAccel(within: 2, [0.7]) == 0.7)
  #expect(Diorama.planAccel(within: 2, []) == 0)
}
