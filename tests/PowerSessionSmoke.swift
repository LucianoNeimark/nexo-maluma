import Foundation
@testable import NexoEnergy

@main
struct PowerSessionSmoke {
    @MainActor static func main() async throws {
        typealias State = PowerSession.Condition
        precondition(PowerSession.condition(externalPower: true, thermal: .nominal) == .ready)
        precondition(PowerSession.condition(externalPower: true, thermal: .fair) == .ready)
        precondition(PowerSession.condition(externalPower: true, thermal: .serious) == .hot)
        precondition(PowerSession.condition(externalPower: true, thermal: .critical) == .hot)
        precondition(PowerSession.condition(externalPower: false, thermal: .nominal) == .battery)
        precondition(PowerSession.condition(externalPower: nil, thermal: .nominal) == .unknown)

        var state = State.battery
        var reads = 0, holds = 0, releases = 0, launches = 0
        var pauses: [State] = []
        let power = PowerSession(read: {
            reads += 1
            return state
        }, hold: {
            precondition(holds == releases)
            holds += 1
            return { releases += 1 }
        })
        let t = SuspendingClock.Instant.now
        func tick(_ seconds: Int) {
            power.poll(now: t.advanced(by: .seconds(seconds)))
        }
        let start = {
            power.start(enabled: true, launch: {
                precondition(holds == releases + 1)
                launches += 1
            }, pause: { reason in
                precondition(holds == releases)
                pauses.append(reason)
            })
        }

        power.start(enabled: false, launch: { launches += 1 }, pause: { _ in preconditionFailure() })
        tick(0)
        power.stop()
        precondition(launches == 1 && reads == 0 && holds == 0)

        start()
        tick(1)
        precondition(pauses == [.battery] && launches == 1 && holds == 0)
        state = .ready
        tick(2)
        tick(61)
        precondition(launches == 1 && holds == 0)
        state = .hot
        tick(62)
        tick(63)
        state = .ready
        tick(64)
        tick(123)
        precondition(launches == 1 && holds == 0)
        tick(124)
        tick(125)
        precondition(launches == 2 && holds == 1 && releases == 0)

        state = .battery
        tick(126)
        tick(127)
        state = .unknown
        tick(128)
        precondition(pauses == [.battery, .hot, .battery, .unknown] && releases == 1)
        state = .ready
        tick(129)
        power.stop()
        tick(190)
        precondition(launches == 2 && holds == 1 && releases == 1)

        start()
        precondition(launches == 3 && holds == 2 && releases == 1)
        power.stop()
        power.stop()
        precondition(releases == 2)
        power.start(enabled: true, launch: { power.stop() }, pause: { _ in preconditionFailure() })
        tick(191)
        precondition(holds == 3 && releases == 3)
        // A pending contribution must be cancellable without spawning a process.
        let app = Contribution(power: power)
        state = .battery
        app.start("nxw_" + String(repeating: "a", count: 43), keepAwake: true)
        precondition(app.running && app.paused && !app.failed)
        app.stop()
        state = .ready
        tick(192)
        tick(260)
        precondition(!app.running && !app.paused && holds == 3)

        let resources = URL(fileURLWithPath: CommandLine.arguments[1])
        let node = Session(resources: resources, power: power)
        func waitReady() async throws {
            for _ in 0..<100 {
                if node.phase == .ready { return }
                try await Task.sleep(for: .milliseconds(30))
            }
            preconditionFailure("Expected ready worker, got \(node.phase) · \(node.message) · \(holds)")
        }
        node.start(ip: "127.0.0.1", token: "fixture", keepAwake: true)
        try await waitReady()
        state = .hot
        tick(261)
        precondition(node.running && node.phase == .paused && holds == releases)
        state = .ready
        tick(262)
        tick(321)
        precondition(node.phase == .paused)
        tick(322)
        try await waitReady()
        node.stop()
        precondition(!node.running && node.phase == .idle && holds == 5 && releases == 5)
        print("PowerSession OK")
    }
}
