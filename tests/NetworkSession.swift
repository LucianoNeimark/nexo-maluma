// swiftc -parse-as-library macos/{PowerSession,Session}.swift tests/NetworkSession.swift -o .build/network-test
// Feed fixtures directly to the pipe reader's parser. Never launch a worker.
import Foundation

@main
struct NetworkSession {
    static let mine = #"{"slot":1,"mine":true,"status":"training","samples":10,"seconds":1.25}"#
    static let peer = #"{"slot":8,"mine":false,"status":"offline","samples":0,"seconds":0}"#

    static func packet(_ nodes: [String], phase: String = "training", round: Int = 2, rounds: Int = 8) -> String {
        let rows = nodes.joined(separator: ",")
        return #"{"event":"network","message":"","snapshot":{"phase":"\#(phase)","round":\#(round),"rounds":\#(rounds),"nodes":[\#(rows)]}}"#
    }

    @MainActor static func main() {
        let session = Session()
        let sample = packet([mine, peer])
        let expected = NetworkSnapshot(phase: "training", round: 2, rounds: 8, nodes: [
            NetworkNode(slot: 1, mine: true, status: "training", samples: 10, seconds: 1.25),
            NetworkNode(slot: 8, mine: false, status: "offline", samples: 0, seconds: 0),
        ])
        precondition(session.snapshot == nil && session.snapshotAt == nil)
        precondition(session.consume(#"{"event":"connecting","message":"Conectando"}"#) == .connecting)
        let before = Date()
        precondition(session.consume(sample) == nil)
        precondition(session.phase == .connecting && session.message == "Conectando")
        precondition(session.snapshot == expected && session.snapshot?.nodes.map(\.id) == [1, 8])
        guard let received = session.snapshotAt else { fatalError("Falta fecha de recepción") }
        precondition(before <= received && received <= Date())

        // Ordinary phase events don't have to carry telemetry, even if a newer
        // worker accidentally includes a field this version can't decode.
        precondition(session.consume(#"{"event":"ready","message":"Listo","snapshot":"?"}"#) == .ready)
        precondition(session.snapshot == expected && session.snapshotAt == received)
        let badNodes = [
            mine.replacingOccurrences(of: #""slot":1"#, with: #""slot":0"#),
            mine.replacingOccurrences(of: #""slot":1"#, with: #""slot":9"#),
            mine.replacingOccurrences(of: #""slot":1"#, with: #""slot":true"#),
            mine.replacingOccurrences(of: "true", with: "1"),
            mine.replacingOccurrences(of: "training", with: "unknown"),
            mine.replacingOccurrences(of: "10", with: "-1"),
            mine.replacingOccurrences(of: "10", with: "1.25"),
            mine.replacingOccurrences(of: "10", with: "1000001"),
            mine.replacingOccurrences(of: "1.25", with: "-0.01"),
            mine.replacingOccurrences(of: "1.25", with: "604800.1"),
            mine.replacingOccurrences(of: "1.25", with: "1e999"),
            mine.replacingOccurrences(of: "1.25", with: #""NaN""#),
        ]
        let badEvents = [
            "", "?", String(repeating: " ", count: 8193) + sample,
            #"{"event":"network","message":""}"#,
            #"{"event":"network","message":"","snapshot":null}"#,
            sample.replacingOccurrences(of: #""message":"""#, with: #""message":"unexpected""#),
            sample.replacingOccurrences(of: "network", with: "unknown"),
            packet([]), packet([peer]), packet([mine, peer.replacingOccurrences(of: "false", with: "true")]),
            packet([mine, peer.replacingOccurrences(of: "8", with: "1")]),
            packet([mine] + Array(repeating: peer, count: 8)),
            packet([mine], phase: "ready"), packet([mine], round: -1),
            packet([mine], round: 9), packet([mine], round: 0, rounds: 0),
            packet([mine], round: 0, rounds: -1), packet([mine], rounds: 13),
        ] + badNodes.map { packet([$0]) }
        for (index, bad) in badEvents.enumerated() {
            precondition(session.consume(bad) == nil)
            precondition(session.snapshot == expected && session.snapshotAt == received,
                         "Se aceptó el paquete inválido \(index)")
            precondition(session.phase == .ready && session.message == "Listo")
        }

        let statuses = ["ready", "training", "done", "offline"]
        let full = (1...8).map { i in
            #"{"slot":\#(i),"mine":\#(i == 5),"status":"\#(statuses[i % 4])","samples":1000000,"seconds":604800}"#
        }
        for phase in ["idle", "training", "evaluating", "completed", "stopped", "failed"] {
            let event = packet(full, phase: phase, round: phase == "idle" ? 0 : 12, rounds: 12)
            let receipt = Date()
            precondition(session.consume(event) == nil)
            precondition(session.snapshot?.phase == phase && session.snapshot?.nodes.count == 8)
            precondition(session.snapshotAt.map { $0 >= receipt } == true)
            precondition(session.phase == .ready && session.message == "Listo")
        }
        precondition(session.consume(#"{"event":"retry","message":"Reintento"}"#) == .retry)
        precondition(session.snapshot == nil && session.snapshotAt == nil)
        session.consume(packet([mine], round: 0, rounds: 1))
        precondition(session.snapshot?.nodes.count == 1 && session.phase == .retry)
        session.consume(#"{"event":"training","message":"Ronda 1"}"#)
        precondition(session.snapshot?.rounds == 1 && session.phase == .training)
        session.stop()
        session.consume(sample)
        precondition(session.phase == .idle && session.snapshot == nil && session.snapshotAt == nil)
        session.consume(#"{"event":"ready","message":"Listo"}"#)
        session.consume(sample)
        precondition(session.snapshot == expected)
        session.consume(#"{"event":"error","message":"Fin"}"#)
        precondition(session.phase == .error && session.message == "Fin")
        precondition(session.snapshot == nil && session.snapshotAt == nil && !session.running)
        print("OK · 1 y 8 nodos, 6 fases, 4 estados, \(badEvents.count) paquetes inválidos y desconexión.")
    }
}
