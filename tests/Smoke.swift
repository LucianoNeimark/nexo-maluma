// Launch exactly the Session used by SwiftUI, outside the GUI, from an extracted ZIP.
import Foundation

@main
struct Smoke {
    @MainActor static func main() async throws {
        let resources = URL(fileURLWithPath: CommandLine.arguments[1])
        let endpoint = CommandLine.arguments[2]
        let report = URL(fileURLWithPath: CommandLine.arguments[3])
        let credential = readLine()!
        let a = Session(resources: resources)
        let b = Session(resources: resources)
        defer { a.stop(); b.stop() }
        let timeout = Date().addingTimeInterval(90)
        a.start(ip: endpoint, token: "invalid-demo-token")
        while a.running && Date() < timeout { try await Task.sleep(for: .milliseconds(100)) }
        guard a.phase == .error, a.message.contains("Clave rechazada"), a.snapshot == nil else {
            print(a.phase, a.message)
            throw TestError.expectedRejection
        }
        print("Autenticación inválida rechazada")
        a.start(ip: endpoint, token: credential)
        b.start(ip: endpoint, token: credential)
        var last = ""
        while Date() < timeout {
            let state = "\(a.phase) \(a.message) | \(b.phase) \(b.message)"
            if state != last { print(state); last = state }
            guard a.running && b.running else { throw TestError.unexpectedExit }
            // Acknowledging a result precedes evaluation. Wait for both subsequent
            // polls to observe the coordinator's completed round.
            if [a, b].allSatisfy({ $0.phase == .sent && $0.message.contains("Ronda 2") }),
               let first = a.snapshot, let second = b.snapshot,
               first.phase == "completed", second.phase == "completed" {
                try verify(first, second, report: report)
                print("Las dos sesiones ven los mismos tres aportes confirmados en la ronda 2.")
                return
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw TestError.timeout
    }
    static func verify(_ first: NetworkSnapshot, _ second: NetworkSnapshot, report: URL) throws {
        let views = [first, second]
        for view in views {
            guard view.round == 2, view.rounds == 2, view.nodes.count == 3,
                  view.nodes.filter(\.mine).count == 1,
                  view.nodes.map(\.samples).sorted() == [53, 53, 54],
                  view.nodes.allSatisfy({ $0.status == "done" && $0.seconds > 0 }) else {
                throw TestError.incompleteContributions
            }
        }
        let nodes = views.map { $0.nodes.sorted { $0.slot < $1.slot } }
        guard nodes[0].first(where: \.mine)?.slot != nodes[1].first(where: \.mine)?.slot,
              zip(nodes[0], nodes[1]).allSatisfy({ lhs, rhs in
                  lhs.slot == rhs.slot && lhs.samples == rhs.samples && lhs.seconds == rhs.seconds
              }) else { throw TestError.inconsistentViews }

        // Compare both native views against the admin state in the Python harness.
        let rows = nodes.map { view in
            view.map { node -> [String: Any] in
                ["slot": node.slot, "mine": node.mine, "samples": node.samples,
                 "seconds": node.seconds, "status": node.status]
            }
        }
        try JSONSerialization.data(withJSONObject: rows).write(to: report, options: .atomic)
    }

    enum TestError: Error {
        case expectedRejection, unexpectedExit, timeout, incompleteContributions, inconsistentViews
    }
}
