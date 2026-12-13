import Foundation
import IOKit.ps
import SwiftUI

/// Local to one opt-in session. The coordinator sees an ordinary worker departure/join.
@MainActor
final class PowerSession {
    enum Condition {
        case ready, battery, hot, unknown

        var message: String {
            switch self {
            case .battery: "Pausa por uso de batería."
            case .hot: "Pausa por temperatura elevada."
            case .unknown: "En pausa. No se pudo verificar la alimentación."
            case .ready: "Energía y temperatura estables."
            }
        }
    }

    nonisolated static func condition(externalPower: Bool?, thermal: ProcessInfo.ThermalState) -> Condition {
        guard let externalPower else { return .unknown }
        guard externalPower else { return .battery }
        switch thermal {
        case .nominal, .fair: return .ready
        case .serious, .critical: return .hot
        @unknown default: return .unknown
        }
    }

    nonisolated static func current() -> Condition {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let source = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue()
        else { return .unknown }
        let external: Bool?
        switch source as String {
        case kIOPSACPowerValue: external = true
        case kIOPSBatteryPowerValue: external = false
        default: external = nil
        }
        return condition(externalPower: external, thermal: ProcessInfo.processInfo.thermalState)
    }

    nonisolated static func preventIdleSleep() -> () -> Void {
        let info = ProcessInfo.processInfo
        let token = info.beginActivity(options: .idleSystemSleepDisabled,
                                       reason: "Nexo · sesión de cómputo")
        return { info.endActivity(token) }
    }

    private let read: () -> Condition
    private let hold: () -> () -> Void
    private var release: (() -> Void)?
    private var monitor: Task<Void, Never>?
    private var launch: (() -> Void)?
    private var pause: ((Condition) -> Void)?
    private var reason: Condition?
    private var stableSince: SuspendingClock.Instant?
    var waiting: Bool { reason != nil }

    init(read: @escaping () -> Condition = PowerSession.current,
         hold: @escaping () -> () -> Void = PowerSession.preventIdleSleep) {
        self.read = read
        self.hold = hold
    }

    func start(enabled: Bool, launch: @escaping () -> Void, pause: @escaping (Condition) -> Void) {
        stop()
        guard enabled else { launch(); return }
        self.launch = launch
        self.pause = pause
        monitor = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(5)) } catch { return }
                guard let self, !Task.isCancelled else { return }
                self.poll()
            }
        }
        poll()
    }

    func poll(now: SuspendingClock.Instant = .now) {
        guard let launch else { return }
        let state = read()
        if state != .ready {
            stableSince = nil
            guard reason != state else { return }
            reason = state
            release?()
            release = nil
            pause?(state)
            return
        }
        guard release == nil else { return }
        // Avoid a reconnect loop if a charger is loose or pressure oscillates.
        if waiting {
            guard let stableSince else {
                self.stableSince = now
                return
            }
            guard stableSince.duration(to: now) >= .seconds(60) else { return }
        }
        stableSince = nil
        reason = nil
        release = hold()
        launch()
    }

    func stop() {
        monitor?.cancel()
        monitor = nil
        launch = nil
        pause = nil
        stableSince = nil
        reason = nil
        release?()
        release = nil
    }
}

struct PowerToggle: View {
    @Binding var enabled: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle("Mantener despierta solo con corriente", isOn: $enabled)
                .toggleStyle(.switch)
            if enabled {
                Text("La pantalla puede apagarse. En batería o con calor excesivo, Nexo pausa el aporte. Reintenta con el mismo código tras un minuto estable.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
