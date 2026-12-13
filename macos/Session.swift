import Foundation
import Combine

enum Phase: String {
    case idle, loading, connecting, ready, training, sent, retry, error

    var title: String {
        switch self {
        case .idle: return "Conectá tu Mac"
        case .loading: return "Preparando el modelo"
        case .connecting: return "Conectando"
        case .ready: return "Listo para entrenar"
        case .training: return "Entrenando"
        case .sent: return "Aporte recibido"
        case .retry: return "Reconectando"
        case .error: return "Revisá la conexión"
        }
    }

    var connected: Bool { self == .ready || self == .training || self == .sent }
}

private struct Event: Decodable {
    let event: String
    let message: String
}

/// One click starts exactly one supervised worker. The credential travels via
/// an anonymous pipe. It never appears on the command line or in the bundle.
@MainActor
final class Session: ObservableObject {
    @Published private(set) var phase: Phase = .idle
    @Published private(set) var message = ""
    @Published private(set) var running = false
    let nodeName = "Mac-" + UUID().uuidString.prefix(6)
    private var process: Process?
    private var input: FileHandle?
    private let resources: URL

    init(resources: URL = Bundle.main.resourceURL ?? Bundle.main.bundleURL) {
        self.resources = resources
    }

    func start(ip: String, token: String) {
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
            var data = try JSONEncoder().encode(["name": nodeName, "ip": ip, "token": secret])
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
        running = true
        phase = .loading
        message = "Verificando el modelo incluido en la app…"
        let reader = incoming.fileHandleForReading
        Task { [weak self] in
            do {
                for try await line in reader.bytes.lines {
                    guard let self, self.process === child else { return }
                    guard let update = try? JSONDecoder().decode(Event.self, from: Data(line.utf8)),
                          let phase = Phase(rawValue: update.event) else { continue }
                    if phase == .error {
                        self.fail(update.message)
                        return
                    }
                    self.phase = phase
                    self.message = update.message
                }
            } catch { /* EOF and worker exit share the recovery path below. */ }
            guard let self, self.process === child else { return }
            self.fail("El motor se cerró. Verificá que macOS esté actualizado y que haya memoria disponible.")
        }
    }

    func stop() {
        let child = process
        process = nil
        try? input?.close()
        input = nil
        if let child, child.isRunning { child.terminate() }
        running = false
        phase = .idle
        message = ""
    }

    private func fail(_ text: String) {
        stop()
        phase = .error
        message = text
    }
}
