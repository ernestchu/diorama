import Foundation

/// A linear mph ruler. Keep the widest excursion through a maneuver, then recover
/// detail around a sustained cruising speed. Time is in seconds from the feed.
struct SpeedScale {
  private(set) var bounds: ClosedRange<Double>
  private var home: ClosedRange<Double>
  private var lastTime: Double
  private var steadySince: Double
  private var anchor: Double
  private var zoom: (from: ClosedRange<Double>, start: Double)?

  init(now: Double, future: Double, time: Double) {
    let lower = max(0, min(50, (now / 5).rounded() * 5 - 15))
    home = lower...(lower + 30)
    bounds = home
    lastTime = time
    steadySince = time
    anchor = now
    fit(now, future)
  }

  mutating func update(now: Double, future: Double, time: Double) {
    if time < lastTime || time - lastTime > 2 {
      self = Self(now: now, future: future, time: time)
      return
    }
    lastTime = time
    // Ignore small speed corrections. A new maneuver interrupts a slow zoom.
    if abs(now - anchor) > 2 || abs(future - now) > 3 {
      steadySince = time
      anchor = now
      if zoom != nil {
        home = bounds
        zoom = nil
      }
    }
    if let zoom {
      let t = min(1, (time - zoom.start) / 4)
      let eased = t * t * (3 - 2 * t)
      // Interpolate screen coordinates so tick movement eases evenly at both ends.
      let fromWeight = (1 - eased) / (zoom.from.upperBound - zoom.from.lowerBound)
      let toWeight = eased / (home.upperBound - home.lowerBound)
      let span = 1 / (fromWeight + toWeight)
      let lower = (zoom.from.lowerBound * fromWeight + home.lowerBound * toWeight) * span
      bounds = lower...(lower + span)
      if t == 1 { bounds = home; self.zoom = nil }
    } else if time - steadySince >= 4 && bounds.upperBound - bounds.lowerBound > 35 && now <= 80 {
      // Preserve the white marker's screen position as far as possible, leaving
      // room for an ordinary 5 mph change in either direction.
      let fraction = (now - bounds.lowerBound) / (bounds.upperBound - bounds.lowerBound)
      let offset = max(5, min(25, 30 * fraction))
      let lower = max(0, min(50, ((now - offset) / 5).rounded() * 5))
      home = lower...(lower + 30)
      zoom = (bounds, time)
      steadySince = time
    }
    fit(now, future)
  }

  private mutating func fit(_ now: Double, _ future: Double) {
    // Ease outward in the last 5 mph, without repeatedly adding padding to
    // the previous frame. Both ends can grow for a long look-ahead.
    func extra(_ room: Double) -> Double {
      if room >= 5 { return 0 }
      if room <= 0 { return 2.5 - room }
      return (5 - room) * (5 - room) / 10
    }
    let low = max(0, min(now, future)), high = max(now, future)
    // During a zoom the target can extend beyond the old range. Interpolate
    // both edges, making an exception only to keep an actual reading visible.
    let left = zoom == nil ? home.lowerBound - extra(low - home.lowerBound) : low
    let right = zoom == nil ? home.upperBound + extra(home.upperBound - high) : high
    let lower = max(0, min(bounds.lowerBound, left))
    let upper = max(bounds.upperBound, min(max(80, high), right))
    bounds = lower...upper
  }
}
