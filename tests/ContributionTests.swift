// swiftc -parse-as-library macos/{PowerSession,Session,Contributions}.swift tests/ContributionTests.swift -o .build/ContributionTests
// The live rows below are fixtures. No session, timer or worker is started.
@main
struct ContributionTests {
    static func history() {
        let rows = Contribution.previous
        precondition(rows.map(\.id) == [1, 2, 3])
        precondition(rows.map(\.layers) == ["0–26", "27–30", "31–47"])
        precondition(rows.map(\.work) == [27, 4, 17] && rows.reduce(0) { $0 + $1.work } == 48)
        precondition(rows.map(\.weights) == ["15,29 GiB", "2,05 GiB", "10,17 GiB"])
        precondition(rows.map(\.peak) == ["4,57 GiB", "0,53 GiB", "1,11 GiB"])
        precondition(rows.allSatisfy { $0.status == "past" && !$0.mine && $0.rate == nil })
    }

    static func liveRows() {
        let mine = Contribution(NetworkNode(slot: 6, mine: true, status: "done", samples: 15, seconds: 2.5))
        precondition(mine.mine && mine.title == "Esta Mac" && mine.id == 6 && mine.online)
        precondition(mine.label == "Recibido" && mine.work == 15 && mine.seconds == 2.5 && mine.rate == 6)
        let peer = Contribution(NetworkNode(slot: 8, mine: false, status: "offline", samples: 3, seconds: 2))
        precondition(!peer.mine && peer.title == "Nodo 8" && peer.id == 8 && !peer.online)
        precondition(peer.label == "Sin conexión" && peer.work == 3 && peer.rate == 1.5)
        precondition(Contribution(id: 1, title: "", status: "ready", work: 0, seconds: 3).rate == nil)
        precondition(Contribution(id: 2, title: "", status: "training", work: 5, seconds: 0).rate == nil)
    }

    static func simulation(_ size: Int) {
        var preview = NetworkPreview(target: size)
        precondition(preview.arrived == 1 && preview.nodes[0].status == "ready")
        precondition(preview.nodes[0].mine && preview.nodes[0].rate == nil)
        for id in [-1, 0, 2, size + 1] { preview.flip(id) }
        precondition(preview.removed.isEmpty)

        // New arrivals get no credit for time before they joined.
        for _ in 0...size {
            let before = preview.nodes
            preview.step()
            let after = preview.nodes
            precondition((before.count...size).contains(after.count))
            precondition(after.map(\.id) == Array(1...after.count))
            precondition(after.filter(\.mine).map(\.id) == [1])
            for (old, new) in zip(before, after) {
                precondition(new.online && new.status == "training" && new.work > old.work)
                precondition(new.seconds == old.seconds + 0.5 && new.rate == Double(new.work) / new.seconds)
            }
            precondition(after.dropFirst(before.count).allSatisfy { $0.work == 0 && $0.seconds == 0 })
        }
        precondition(preview.nodes.count == size)

        // Disconnect the last slot while the others continue contributing.
        let last = preview.nodes[size - 1]
        let first = preview.nodes[0]
        preview.flip(size)
        for _ in 0..<3 { preview.step() }
        let offline = preview.nodes[size - 1]
        precondition(!offline.online && offline.work == last.work && offline.seconds == last.seconds)
        precondition(preview.nodes[0].work > first.work && preview.nodes.filter(\.online).count == size - 1)

        preview.paused = true
        let frozen = preview
        for _ in 0..<4 { preview.step() }
        precondition(preview.tick == frozen.tick && preview.removed == frozen.removed)
        precondition(preview.samples == frozen.samples && preview.times == frozen.times)
        preview.paused = false
        preview.flip(size)
        preview.step()
        let resumed = preview.nodes[size - 1]
        precondition(resumed.online && resumed.work > last.work && resumed.seconds == last.seconds + 0.5)

        // Zero active nodes must leave all previously credited work intact.
        for id in 1...size { preview.flip(id) }
        let stopped = preview
        preview.step()
        precondition(preview.nodes.allSatisfy { !$0.online })
        precondition(preview.samples == stopped.samples && preview.times == stopped.times)
        preview.flip(1)
        preview.step()
        precondition(preview.nodes.filter(\.online).map(\.id) == [1])
        precondition(preview.samples[1] > stopped.samples[1])
        precondition(preview.samples.dropFirst(2) == stopped.samples.dropFirst(2))
    }

    static func main() {
        history()
        liveRows()
        for size in [3, 8, 12, 24, 48, 64] { simulation(size) }
        print("OK · Historial 14B, aportes/s, 6 tamaños, pausas, salidas y reconexiones.")
    }
}
