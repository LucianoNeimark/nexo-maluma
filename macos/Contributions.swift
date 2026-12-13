import SwiftUI

// Shares refer to one well-defined unit per view. Layer count, samples and
// reported elapsed seconds are deliberately never described as FLOPS.
enum DisplayMode: String, CaseIterable {
    case live = "Mi red"
    case record = "Ensayo 14B"
    case demo = "Simular red"
    case lab = "Laboratorio"
}

struct Contribution: Identifiable {
    let id: Int
    let title: String
    let mine: Bool
    let status: String
    let work: Int
    let seconds: Double
    var layers: String = ""
    var weights: String = ""
    var peak: String = ""

    var online: Bool { status != "offline" }
    var rate: Double? { seconds > 0 && work > 0 ? Double(work) / seconds : nil }
    var label: String {
        switch status {
        case "ready": return "Disponible"
        case "training": return "Calculando"
        case "done": return "Recibido"
        case "past": return "Verificado"
        default: return "Sin conexión"
        }
    }

    init(id: Int, title: String, mine: Bool = false, status: String,
         work: Int, seconds: Double = 0, layers: String = "", weights: String = "", peak: String = "") {
        self.id = id; self.title = title; self.mine = mine; self.status = status
        self.work = work; self.seconds = seconds
        self.layers = layers; self.weights = weights; self.peak = peak
    }

    init(_ node: NetworkNode) {
        self.init(id: node.slot, title: node.mine ? "Esta Mac" : "Nodo \(node.slot)", mine: node.mine,
                  status: node.status, work: node.samples, seconds: node.seconds)
    }

    // Only aggregates from the synthetic 24-step LoRA run. Not a live feed.
    static let previous = [
        Contribution(id: 1, title: "Mac A", status: "past", work: 27,
                     layers: "0–26", weights: "15,29 GiB", peak: "4,57 GiB"),
        Contribution(id: 2, title: "Mac B", status: "past", work: 4,
                     layers: "27–30", weights: "2,05 GiB", peak: "0,53 GiB"),
        Contribution(id: 3, title: "Mac C", status: "past", work: 17,
                     layers: "31–47", weights: "10,17 GiB", peak: "1,11 GiB")
    ]
}

// A local, bounded visual replay. Ticks are for the illustration only.
// No network calls or real assignments. Never mixed with the live session.
struct NetworkPreview {
    var target = 12
    var tick = 0
    var paused = false
    var removed = Set<Int>()
    var samples = [Int](repeating: 0, count: 65)
    var times = [Double](repeating: 0, count: 65)

    var arrived: Int { min(target, 1 + tick * max(1, target / 12)) }
    var nodes: [Contribution] {
        (1...arrived).map { slot in
            Contribution(id: slot, title: slot == 1 ? "Esta Mac" : "Nodo \(slot)", mine: slot == 1,
                         status: removed.contains(slot) ? "offline" : (tick == 0 ? "ready" : "training"),
                         work: samples[slot], seconds: times[slot])
        }
    }
    mutating func step() {
        guard !paused else { return }
        for id in 1...arrived where !removed.contains(id) {
            samples[id] += 2 + ((id * 7) % 11) + ((tick + id) % 3)
            times[id] += 0.5
        }
        tick += 1
    }
    mutating func flip(_ id: Int) {
        guard (1...arrived).contains(id) else { return }
        if !removed.insert(id).inserted { removed.remove(id) }
    }
}
