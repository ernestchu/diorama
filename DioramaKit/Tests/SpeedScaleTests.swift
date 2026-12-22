import Testing
@testable import DioramaUI

@Test func cruiseHoldsThroughCorrections() {
  for mph in [35.0, 60.0] {
    var ruler = SpeedScale(now: mph, future: mph - 5, time: 0)
    let original = ruler.bounds
    #expect(original == (mph - 15)...(mph + 15))
    for i in 1...400 {
      let speed = mph + (i.isMultiple(of: 2) ? 1.5 : -1.5)
      ruler.update(now: speed, future: speed - 2, time: Double(i) / 20)
      #expect(ruler.bounds == original)
    }
  }
}

@Test func stopAndRestartHoldTheWideRange() {
  var scale = SpeedScale(now: 35, future: 30, time: 0)
  for i in 1...35 {
    let mph = Double(35 - i)
    let previous = scale.bounds
    scale.update(now: mph, future: max(0, mph - 5), time: Double(i) / 4)
    #expect(scale.bounds.lowerBound <= previous.lowerBound)
    #expect(scale.bounds.upperBound == 50)
    #expect(scale.bounds.contains(max(0, mph - 5)))
  }
  #expect(scale.bounds == 0...50)
  for second in 9...11 {
    scale.update(now: 0, future: 0, time: Double(second))
    #expect(scale.bounds == 0...50)
  }
  scale.update(now: 1, future: 10, time: 12)
  #expect(scale.bounds == 0...50)
}

@Test func aRampWidensThenGraduallyRefocuses() {
  var scale = SpeedScale(now: 0, future: 0, time: 0)
  for i in 1...60 {
    let mph = Double(i)
    let previous = scale.bounds.upperBound
    scale.update(now: mph, future: mph + 8, time: mph / 4)
    #expect(scale.bounds.contains(mph + 8))
    #expect((0...1.001).contains(scale.bounds.upperBound - previous))
    #expect(scale.bounds.lowerBound == 0)
  }
  let wide = scale.bounds
  for i in 1...180 {
    let previous = scale.bounds
    scale.update(now: 60, future: 60, time: 15 + Double(i) / 20)
    if i <= 80 { #expect(scale.bounds == wide) }
    #expect(abs(scale.bounds.lowerBound - previous.lowerBound) < 1)
    #expect(abs(scale.bounds.upperBound - previous.upperBound) < 1)
  }
  #expect(scale.bounds == 35...65)
  scale.update(now: 60, future: 0, time: 25)
  #expect(scale.bounds.contains(0))
  scale.update(now: 82, future: 88, time: 26)
  #expect(scale.bounds.contains(88))
  scale.update(now: 5, future: 10, time: 30)
  #expect(scale.bounds == 0...30)
}
