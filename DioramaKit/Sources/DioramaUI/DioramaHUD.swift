#if canImport(SwiftUI) && canImport(MetalKit)
  import DioramaCore
  import SwiftUI

  private let forecast = Color(red: 0.25, green: 0.9, blue: 1)

  extension DioramaCamera {
    /// Keep the ego car above the dials in the live view and its preview, without changing saved camera positions.
    var withGaugeClearance: Self {
      var adjusted = self
      adjusted.road.shift -= 0.06
      adjusted.bird.shift -= 0.26
      return adjusted
    }
  }

  struct DioramaHUD: View {
    let hud: DioramaPlayer.HUD
    let seconds: Double
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
      VStack(alignment: .leading) {
        VStack(alignment: .leading, spacing: 4) {
          Text(hud.mode).font(.system(size: 11, weight: .medium)).tracking(0.6)
          if let lead = hud.lead { Text("Lead \(lead) m").font(.system(size: 13).monospacedDigit()) }
        }
        .padding(.horizontal, 12).padding(.vertical, 9)
        .background(.black.opacity(0.72), in: .rect(cornerRadius: 14))

        Spacer()
        VStack(spacing: 0) {
          HStack(spacing: 8) {
            gauge(.speed, plan: hud.planSpeed)
            gauge(.acceleration, plan: hud.planAccel)
          }
          HStack(spacing: 18) {
            Label("NOW", systemImage: "circle.fill")
            Label("+\(seconds.formatted(.number.precision(.fractionLength(0...1)))) s", systemImage: "diamond.fill")
              .foregroundStyle(forecast)
          }
          .font(.system(size: 12, weight: .semibold, design: .rounded).monospacedDigit())
          .imageScale(.small)
          .accessibilityHidden(true)
        }
        .padding(.horizontal, 12).padding(.vertical, 12)
        .frame(maxWidth: 370)
        .background(
          LinearGradient(colors: [Color(white: 0.13), Color(white: 0.045)], startPoint: .top, endPoint: .bottom).opacity(0.94),
          in: .rect(cornerRadius: 32))
        .overlay { RoundedRectangle(cornerRadius: 32).strokeBorder(.white.opacity(0.16)) }
        .frame(maxWidth: .infinity)
      }
      .foregroundStyle(.white)
      .allowsHitTesting(false)
    }

    private func gauge(_ kind: Dial.Kind, plan: [Double]) -> some View {
      let factor = kind == .speed ? Diorama.mph : 1
      let now = plan[0] * factor
      let future = Diorama.interp(seconds, Diorama.tIdxs, plan) * factor
      let readings = AnimatablePair(now, future)
      return Dial(kind: kind, animatableData: readings)
        .aspectRatio(1.2, contentMode: .fit)
        .animation(reduceMotion ? nil : .smooth(duration: 0.28), value: readings)
        .accessibilityElement()
        .accessibilityLabel(kind == .speed ? "Speed in miles per hour" : "Acceleration in meters per second squared")
        .accessibilityValue("\(now, specifier: "%.1f") now, \(future, specifier: "%.1f") in \(seconds, specifier: "%.1f") seconds")
    }
  }

  private struct Dial: View, Animatable {
    enum Kind { case speed, acceleration }
    let kind: Kind
    var animatableData: AnimatablePair<Double, Double>

    var body: some View {
      Canvas { ctx, size in
        // Fixed drawing coordinates keep the tick marks and needles aligned at every size.
        ctx.scaleBy(x: size.width / 168, y: size.height / 140)
        ctx.translateBy(x: 84, y: 82)
        let speed = kind == .speed
        let steps = speed ? 50 : 40
        func angle(_ fraction: Double) -> Double { (fraction * 250 - 215) * .pi / 180 }
        func point(_ a: Double, _ radius: Double) -> CGPoint { CGPoint(x: radius * cos(a), y: radius * sin(a)) }
        func line(_ from: CGPoint, _ to: CGPoint, _ color: Color, _ width: Double) {
          var path = Path()
          path.move(to: from)
          path.addLine(to: to)
          ctx.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: width, lineCap: .round))
        }
        func arc(_ a: Double, _ b: Double, radius: Double) -> Path {
          var path = Path()
          path.addArc(center: .zero, radius: radius, startAngle: .radians(a), endAngle: .radians(b), clockwise: b < a)
          return path
        }

        ctx.stroke(arc(angle(0), angle(1), radius: 77), with: .color(.white.opacity(0.18)), lineWidth: 2)
        for i in 0...steps {
          let a = angle(Double(i) / Double(steps))
          let major = i.isMultiple(of: 5)
          line(point(a, major ? 64 : 69), point(a, 73), .white.opacity(major ? 0.95 : 0.45), major ? 2 : 1)
          if i.isMultiple(of: 10) {
            let value = speed ? i * 2 : i / 5 - 4
            let label = Text(value > 0 && !speed ? "+\(value)" : "\(value)")
              .font(.system(size: 12, weight: .medium, design: .rounded)).foregroundColor(.white.opacity(0.88))
            // Put the end labels just beyond the sweep so a stationary needle leaves zero legible.
            let offset = i == 0 ? -0.19 : i == steps ? 0.19 : 0
            ctx.draw(label, at: point(a + offset, 52))
          }
        }
        let unit = Text(speed ? "MPH" : "m/s²").font(.system(size: 13, weight: .bold, design: .rounded))
          .foregroundColor(.white.opacity(0.8))
        ctx.draw(unit, at: CGPoint(x: 0, y: 30))

        func reading(_ value: Double) -> Double {
          angle(Diorama.clamp(speed ? value / 100 : (value + 4) / 8, 0, 1))
        }
        let now = reading(animatableData.first)
        let future = reading(animatableData.second)
        // Fade out sub-tick fluctuations. The sweep collapses with the actual gap, even if the plan changes.
        let mergeAngle = speed ? 0.045 : 0.09  // about 1 mph or 0.16 m/s²
        let visibility = Diorama.clamp((abs(future - now) - mergeAngle) / 0.065, 0, 1)
        if visibility > 0 {
          var fan = arc(now, future, radius: 74)
          fan.addLine(to: .zero)
          fan.closeSubpath()
          ctx.fill(fan, with: .radialGradient(Gradient(colors: [.clear, forecast.opacity(0.4 * visibility)]),
            center: .zero, startRadius: 10, endRadius: 74))
          ctx.stroke(arc(now, future, radius: 77), with: .color(forecast.opacity(visibility)), lineWidth: 3)
          line(.zero, point(future, 74), forecast.opacity(visibility), 2)
          var tip = Path()
          tip.move(to: point(future, 82))
          tip.addLine(to: point(future + 0.06, 77))
          tip.addLine(to: point(future, 72))
          tip.addLine(to: point(future - 0.06, 77))
          ctx.fill(tip, with: .color(forecast.opacity(visibility)))
        }
        line(.zero, point(now, 75), .black.opacity(0.65), 6)
        line(.zero, point(now, 75), .white, 3)
        ctx.fill(Path(ellipseIn: CGRect(x: -7, y: -7, width: 14, height: 14)), with: .color(.white))
        ctx.fill(Path(ellipseIn: CGRect(x: -4, y: -4, width: 8, height: 8)), with: .color(.black))
      }
    }
  }
#endif
