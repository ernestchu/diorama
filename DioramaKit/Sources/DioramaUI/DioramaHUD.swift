#if canImport(SwiftUI) && canImport(MetalKit)
  import DioramaCore
  import SwiftUI

  private let forecast = Color(red: 0.25, green: 0.9, blue: 1)

  struct DioramaHUD: View {
    let hud: DioramaPlayer.HUD
    let seconds: Double
    let frameTime: Double
    @State private var scale: SpeedScale?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
      let now = hud.planSpeed[0] * Diorama.mph
      let future = Diorama.interp(seconds, Diorama.tIdxs, hud.planSpeed) * Diorama.mph
      let bounds = (scale ?? SpeedScale(now: now, future: future, time: frameTime)).bounds
      let readings = AnimatablePair(AnimatablePair(now, future), AnimatablePair(bounds.lowerBound, bounds.upperBound))
      VStack(alignment: .leading, spacing: 10) {
        HStack(spacing: 10) {
          Text(hud.mode).tracking(0.6).lineLimit(1).minimumScaleFactor(0.8)
          if let lead = hud.lead {
            Text("Lead \(lead) m").monospacedDigit().foregroundStyle(.white.opacity(0.75))
          }
        }
        .font(.system(size: 12, weight: .medium))
        .padding(.horizontal, 12).padding(.vertical, 9)
        .background(.black.opacity(0.72), in: .capsule)
        .padding(.trailing, 54)
        .frame(height: 42)

        VStack(spacing: 6) {
          HStack(spacing: 16) {
            Text("MPH").tracking(1)
            Spacer()
            Label("NOW", systemImage: "capsule.portrait.fill")
            Label("+\(seconds.formatted(.number.precision(.fractionLength(0...1)))) s", systemImage: "capsule.portrait.fill")
              .foregroundStyle(forecast)
          }
          .font(.system(size: 12, weight: .semibold, design: .rounded).monospacedDigit())
          .imageScale(.small)
          SpeedBar(animatableData: readings)
            .frame(height: 53)
            .animation(reduceMotion ? nil : .smooth(duration: 0.28), value: readings)
        }
        .padding(.horizontal, 16)
        .frame(height: 108)
        .background(Color(white: 0.07).opacity(0.93), in: .rect(cornerRadius: 22))
        .overlay { RoundedRectangle(cornerRadius: 22).strokeBorder(.white.opacity(0.16)) }
        .accessibilityElement()
        .accessibilityLabel("Speed in miles per hour")
        .accessibilityValue("\(now, specifier: "%.1f") now, \(future, specifier: "%.1f") in \(seconds, specifier: "%.1f") seconds")
      }
      .foregroundStyle(.white)
      .allowsHitTesting(false)
      .onChange(of: AnimatablePair(readings.first, frameTime), initial: true) {
        if scale == nil {
          scale = SpeedScale(now: now, future: future, time: frameTime)
        } else {
          scale?.update(now: now, future: future, time: frameTime)
        }
      }
    }
  }

  private struct SpeedBar: View, Animatable {
    typealias Pair = AnimatablePair<Double, Double>
    var animatableData: AnimatablePair<Pair, Pair>

    var body: some View {
      GeometryReader { geometry in
        let span = max(1, geometry.size.width - 24)
        // Interpolate endpoints and readings together so the labels and glass never drift apart.
        let lower = min(animatableData.second.first, max(0, min(animatableData.first.first, animatableData.first.second)))
        let upper = max(animatableData.second.second, animatableData.first.first, animatableData.first.second)
        let width = upper - lower
        let x: (Double) -> CGFloat = { mph in 12 + span * (mph - lower) / width }
        let now = x(max(0, animatableData.first.first))
        let future = x(max(0, animatableData.first.second))
        let separation = Diorama.clamp((abs(future - now) - 4) / 16, 0, 1)
        let blend = separation * separation * (3 - 2 * separation)

        Canvas { ctx, _ in
          // Fade intermediate marks as the scale widens instead of relabeling fixed ticks.
          let detail = Diorama.clamp((span * 5 / width - 28) / 10, 0, 1)
          for mph in max(0, Int(lower) - 2)...(Int(upper) + 2) {
            let position = x(Double(mph))
            let major = mph.isMultiple(of: 5)
            let alwaysVisible = mph.isMultiple(of: 10) || (!major && mph.isMultiple(of: 2))
            let outside = max(0, 12 - position, position - (span + 12))
            let opacity = (alwaysVisible ? 1 : detail) * max(0, 1 - outside / 6)
            guard opacity > 0 else { continue }
            let tick = CGRect(x: position - 0.5, y: 27, width: 1, height: major ? 8 : 4)
            ctx.fill(Path(tick), with: .color(.white.opacity((major ? 0.8 : 0.32) * opacity)))
            if major {
              let label = Text("\(mph)").font(.system(size: 12, weight: .medium, design: .rounded))
                .foregroundColor(.white.opacity(0.85 * opacity))
              ctx.draw(label, at: CGPoint(x: position, y: 46))
            }
          }

          func track(_ start: CGFloat, _ end: CGFloat, _ color: Color) {
            let rect = CGRect(x: min(start, end), y: 10.5, width: abs(end - start), height: 5)
            ctx.fill(Path(roundedRect: rect, cornerRadius: 2.5), with: .color(color))
          }
          track(x(lower), x(upper), .white.opacity(0.18))
          track(x(lower), now, .white.opacity(0.9))
          let gap = CGRect(x: min(now, future), y: 10.5, width: abs(future - now), height: 5)
          ctx.fill(Path(gap), with: .linearGradient(Gradient(colors: [.white, forecast]),
            startPoint: CGPoint(x: now, y: 13), endPoint: CGPoint(x: future, y: 13)))
        }

        // Both lenses stay in the hierarchy so the glass joins as the readings approach.
        if #available(iOS 26, macOS 26, *) {
          GlassMarkers(now: now, future: future, blend: blend)
        } else {
          Capsule().fill(forecast.opacity(blend)).frame(width: 8, height: 24).position(x: future, y: 13)
          Capsule().fill(.white).frame(width: 8, height: 24).position(x: now, y: 13)
        }
      }
    }
  }

  @available(iOS 26, macOS 26, *)
  private struct GlassMarkers: View {
    let now: CGFloat
    let future: CGFloat
    let blend: Double
    var body: some View {
      // Let SwiftUI form the bridge. Only the emerging lens grows, with both centers on the scale.
      let scale = 0.52 + 0.48 * blend
      GlassEffectContainer(spacing: 11) {
        ZStack {
          Capsule().fill(forecast.opacity(blend))
            .frame(width: 3.5, height: 17 * scale)
            .frame(width: 14 * scale, height: 28 * scale)
            .glassEffect(.regular.tint(forecast.opacity(0.56 * blend)), in: .capsule)
            .position(x: future, y: 13)
          Capsule().fill(.white)
            .frame(width: 3.5, height: 17)
            .frame(width: 14, height: 28)
            .glassEffect(.regular.tint(.white.opacity(0.32)), in: .capsule)
            .position(x: now, y: 13)
        }
      }
    }
  }
#endif
