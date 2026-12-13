import Foundation
import Combine
import CoreLocation

enum Phase: String {
    case idle, loading, connecting, ready, training, sent, retry, paused, error

    var title: String {
        switch self {
        case .idle: return "Conectá tu Mac"
        case .loading: return "Preparando el modelo"
        case .connecting: return "Conectando"
        case .ready: return "Listo para entrenar"
        case .training: return "Entrenando"
        case .sent: return "Aporte recibido"
        case .retry: return "Reconectando"
        case .paused: return "Aporte en pausa"
        case .error: return "Revisá la conexión"
        }
    }

    var connected: Bool { self == .ready || self == .training || self == .sent }
}

/// Telemetry uses anonymous slots. Neither names nor coordinates are decoded.
struct NetworkNode: Identifiable, Decodable, Equatable {
    let slot: Int
    let mine: Bool
    let status: String
    let samples: Int
    let seconds: Double
    var id: Int { slot }
}

struct NetworkSnapshot: Decodable, Equatable {
    let phase: String
    let round: Int
    let rounds: Int
    let nodes: [NetworkNode]
}

// Keep memberwise initializers available for previews and offline fixtures.
extension NetworkNode {
    private enum Keys: String, CodingKey { case slot, mine, status, samples, seconds }

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: Keys.self)
        slot = try fields.decode(Int.self, forKey: .slot)
        mine = try fields.decode(Bool.self, forKey: .mine)
        status = try fields.decode(String.self, forKey: .status)
        samples = try fields.decode(Int.self, forKey: .samples)
        seconds = try fields.decode(Double.self, forKey: .seconds)
        guard (1...8).contains(slot), ["ready", "training", "done", "offline"].contains(status),
              (0...1_000_000).contains(samples), seconds.isFinite, (0...604_800).contains(seconds) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath,
                                                    debugDescription: "Nodo fuera del protocolo."))
        }
    }
}

extension NetworkSnapshot {
    private enum Keys: String, CodingKey { case phase, round, rounds, nodes }

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: Keys.self)
        phase = try fields.decode(String.self, forKey: .phase)
        round = try fields.decode(Int.self, forKey: .round)
        rounds = try fields.decode(Int.self, forKey: .rounds)
        nodes = try fields.decode([NetworkNode].self, forKey: .nodes)
        guard ["idle", "training", "evaluating", "completed", "stopped", "failed"].contains(phase),
              (1...12).contains(rounds), (0...rounds).contains(round),
              (1...8).contains(nodes.count), Set(nodes.map(\.slot)).count == nodes.count,
              nodes.filter(\.mine).count == 1 else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath,
                                                    debugDescription: "Vista de red inválida."))
        }
    }
}

private struct Event: Decodable {
    let event: String
    let message: String
    let snapshot: NetworkSnapshot?

    private enum Keys: String, CodingKey { case event, message, snapshot }

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: Keys.self)
        event = try fields.decode(String.self, forKey: .event)
        message = try fields.decode(String.self, forKey: .message)
        snapshot = event == "network" && message.isEmpty
            ? try fields.decode(NetworkSnapshot.self, forKey: .snapshot) : nil
    }
}

/// One click starts exactly one supervised worker. The credential travels via
/// an anonymous pipe. It never appears on the command line or in the bundle.
@MainActor
final class Session: NSObject, ObservableObject, @preconcurrency CLLocationManagerDelegate {
    @Published private(set) var phase: Phase = .idle
    @Published private(set) var message = ""
    @Published private(set) var running = false
    @Published private(set) var snapshot: NetworkSnapshot?
    @Published private(set) var snapshotAt: Date?
    let nodeName = "Mac-" + UUID().uuidString.prefix(6)
    private var process: Process?
    private var input: FileHandle?
    private let resources: URL
    private let power: PowerSession
    private var areaManager: CLLocationManager?
    private var requestedAt: Date?

    init(resources: URL = Bundle.main.resourceURL ?? Bundle.main.bundleURL, power: PowerSession? = nil) {
        self.resources = resources
        self.power = power ?? PowerSession()
    }

    func start(ip: String, token: String, shareLocation: Bool = false, keepAwake: Bool = false) {
        guard !running else { return }
        let ip = ip.trimmingCharacters(in: .whitespacesAndNewlines)
        let secret = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !ip.isEmpty, ip.utf8.count <= 32 else {
            fail("Ingresá la IPv4 privada del coordinador, por ejemplo 100.90.0.1.")
            return
        }
        guard !secret.isEmpty, secret.utf8.count <= 512 else {
            fail("Pegá la clave de sesión que te pasó el coordinador.")
            return
        }
        running = true
        power.start(enabled: keepAwake, launch: { [weak self] in
            self?.launch(ip: ip, secret: secret, shareLocation: shareLocation)
        }, pause: { [weak self] condition in
            guard let self else { return }
            self.disconnectWorker()
            self.phase = .paused
            self.message = condition.message + " Nexo reintenta tras un minuto estable."
        })
    }

    private func launch(ip: String, secret: String, shareLocation: Bool) {
        let child = Process()
        let outgoing = Pipe()
        let incoming = Pipe()
        child.executableURL = resources.appendingPathComponent("runtime/bin/python3.12")
        child.arguments = ["-I", "-B", "-u", resources.appendingPathComponent("project/nexo/desktop.py").path]
        child.currentDirectoryURL = resources.appendingPathComponent("project")
        child.environment = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": FileManager.default.homeDirectoryForCurrentUser.path,
            "TMPDIR": FileManager.default.temporaryDirectory.path,
            "LANG": "en_US.UTF-8", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false"
        ]
        child.standardInput = outgoing
        child.standardOutput = incoming
        child.standardError = FileHandle.nullDevice
        do {
            var settings = ["name": nodeName, "ip": ip, "token": secret]
            if shareLocation { settings["zone"] = TimeZone.current.identifier }
            var data = try JSONEncoder().encode(settings)
            data.append(10)
            try child.run()
            try outgoing.fileHandleForWriting.write(contentsOf: data)
        } catch {
            if child.isRunning { child.terminate() }
            fail("No se pudo iniciar el motor local. Volvé a abrir la app completa en una Mac con Apple Silicon.")
            return
        }

        process = child
        input = outgoing.fileHandleForWriting
        phase = .loading
        message = "Verificando el modelo incluido en la app…"
        let reader = incoming.fileHandleForReading
        Task { [weak self] in
            var pendingArea = shareLocation
            do {
                for try await line in reader.bytes.lines {
                    guard let self, self.process === child else { return }
                    guard let phase = self.consume(line) else { continue }
                    if phase == .error { return }
                    // Only after the worker has authenticated and read the first line.
                    if pendingArea && phase.connected {
                        pendingArea = false
                        self.requestArea()
                    }
                }
            } catch { /* EOF and worker exit share the recovery path below. */ }
            guard let self, self.process === child else { return }
            self.fail("El motor se cerró. Verificá que macOS esté actualizado y que haya memoria disponible.")
        }
    }

    /// A snapshot may arrive just before ready. Only a local phase event can
    /// change connection state or cause the caller to request a location.
    @discardableResult
    func consume(_ line: String) -> Phase? {
        guard line.utf8.count <= 8192,
              let update = try? JSONDecoder().decode(Event.self, from: Data(line.utf8)) else { return nil }
        if let network = update.snapshot {
            guard phase != .idle, phase != .error, phase != .paused else { return nil }
            snapshot = network
            snapshotAt = Date()
            return nil
        }
        guard let next = Phase(rawValue: update.event) else { return nil }
        if next == .error {
            fail(update.message)
            return next
        }
        if !next.connected { clearNetwork() }
        phase = next
        message = update.message
        return next
    }

    private func clearNetwork() {
        snapshot = nil
        snapshotAt = nil
    }

    func stop() {
        power.stop()
        disconnectWorker()
        running = false
        phase = .idle
        message = ""
    }

    private func disconnectWorker() {
        clearNetwork()
        cancelArea()
        let child = process
        process = nil
        try? input?.close()
        input = nil
        if let child, child.isRunning { child.terminate() }
    }

    // A new delegate source per connection makes late callbacks identifiable.
    private func requestArea() {
        let manager = CLLocationManager()
        areaManager = manager
        manager.desiredAccuracy = kCLLocationAccuracyThreeKilometers
        manager.delegate = self
        if manager.authorizationStatus == .notDetermined {
            manager.requestWhenInUseAuthorization()
        } else {
            locationManagerDidChangeAuthorization(manager)
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard manager === areaManager, manager.authorizationStatus != .notDetermined else { return }
        guard manager.authorizationStatus == .authorizedAlways else {
            cancelArea()
            return
        }
        guard requestedAt == nil else { return }
        requestedAt = Date()
        manager.requestLocation()
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard manager === areaManager else { return }
        defer { cancelArea() }
        guard let requestedAt, let location = locations.last,
              location.timestamp >= requestedAt,
              (0...60).contains(-location.timestamp.timeIntervalSinceNow),
              location.horizontalAccuracy >= 0, CLLocationCoordinate2DIsValid(location.coordinate),
              manager.authorizationStatus == .authorizedAlways,
              let input, process?.isRunning == true else { return }

        // Round on the Mac before crossing the pipe. Never serialize CLLocation.
        let area = String(format: "%.1f,%.1f", locale: Locale(identifier: "en_US_POSIX"),
                          location.coordinate.latitude, location.coordinate.longitude)
        guard var data = try? JSONEncoder().encode(["area": area]) else { return }
        data.append(10)
        guard data.count <= 80, data.allSatisfy({ $0 < 128 }) else { return }
        try? input.write(contentsOf: data)
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        if manager === areaManager { cancelArea() }
    }

    private func cancelArea() {
        areaManager?.delegate = nil
        areaManager?.stopUpdatingLocation()
        areaManager = nil
        requestedAt = nil
    }

    private func fail(_ text: String) {
        stop()
        phase = .error
        message = text
    }
}
